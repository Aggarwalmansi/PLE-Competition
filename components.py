"""Harness components (each switchable by an env flag for ablations).

All logic is generic: it reads only the task instruction and the container state at
run time. No task names, answers or dataset-specific strings appear here.

  PLE_GATE=1   H1 deliverable-completeness gate before finishing
  PLE_CTRL=1   H5 budget/step controller: loop detection + write-early nudge
"""

from __future__ import annotations

import json
import os
import re
import shlex

GATE = os.environ.get("PLE_GATE", "0") == "1"
CTRL = os.environ.get("PLE_CTRL", "0") == "1"
GATE_ROUNDS = int(os.environ.get("PLE_GATE_ROUNDS", "2"))
LOOP_REPEATS = int(os.environ.get("PLE_LOOP_REPEATS", "3"))
WRITE_EARLY_FRAC = float(os.environ.get("PLE_WRITE_EARLY_FRAC", "0.4"))

DELIVERABLE_EXT = (
    "zip docx xlsx xlsm pptx pdf md txt csv json yaml yml ifc py html xml dxf svg png "
    "xml tex rtf odt ods".split())
_PATH_RE = re.compile(r"(?<![\w.-])(/(?:[\w.@+-]+/)*[\w.@+-]*)")
_NAME_RE = re.compile(r"(?<![/\w.-])([\w@+-][\w.@+-]*\.(?:" + "|".join(DELIVERABLE_EXT) + r"))\b", re.I)
_OUTPUT_HINT = re.compile(r"(output|outputs|submission|deliverable|result|report|issued|export)", re.I)
_SKIP_PREFIX = ("/usr/", "/bin/", "/etc/", "/proc/", "/dev/", "/sys/", "/lib", "/opt/harness", "/tmp/")


def extract_paths(instruction: str) -> list[str]:
  """Absolute paths mentioned in the instruction (files and directories)."""
  out = []
  for m in _PATH_RE.finditer(instruction):
    p = m.group(1).rstrip(".,;:)'\"`")
    if len(p) < 3 or p.startswith(_SKIP_PREFIX) or "//" in p:
      continue
    if p not in out:
      out.append(p)
  return out


def extract_names(instruction: str) -> list[str]:
  """Bare deliverable-looking filenames (e.g. memo.docx) mentioned without a path."""
  names = []
  for m in _NAME_RE.finditer(instruction):
    n = m.group(1)
    if n not in names and "/" not in n:
      names.append(n)
  return names


# Runs inside the task container: reports existence / size / validity of candidates.
CHECK_SNIPPET = r'''
import json, os, sys, zipfile
def check(p):
    r = {"path": p}
    if p.endswith("/") or os.path.isdir(p):
        r["kind"] = "dir"
        if not os.path.isdir(p):
            r["exists"] = False; return r
        files = [os.path.join(a, f) for a, _, fs in os.walk(p) for f in fs]
        r["exists"] = True; r["n_files"] = len(files)
        r["ok"] = len(files) > 0
        return r
    r["kind"] = "file"
    if not os.path.isfile(p):
        r["exists"] = False; return r
    r["exists"] = True; r["size"] = os.path.getsize(p)
    ext = p.rsplit(".", 1)[-1].lower() if "." in os.path.basename(p) else ""
    ok, why = r["size"] > 0, "" if r["size"] > 0 else "empty file"
    try:
        if ok and ext in ("zip", "docx", "xlsx", "xlsm", "pptx", "odt", "ods"):
            if not zipfile.is_zipfile(p):
                ok, why = False, "not a valid zip container (wrong format for ." + ext + ")"
            else:
                with zipfile.ZipFile(p) as z:
                    bad = z.testzip(); names = z.namelist()
                    r["entries"] = names[:40]; r["n_entries"] = len(names)
                    if bad: ok, why = False, "corrupt member " + bad
                    if ext == "docx" and "word/document.xml" not in names: ok, why = False, "not a real .docx"
                    if ext in ("xlsx", "xlsm") and not any(n.startswith("xl/") for n in names): ok, why = False, "not a real .xlsx"
                    if ext == "zip" and not names: ok, why = False, "empty zip"
        elif ok and ext == "pdf":
            with open(p, "rb") as f:
                if not f.read(5).startswith(b"%PDF"): ok, why = False, "not a real PDF"
        elif ok and ext == "json":
            json.load(open(p))
        elif ok and ext == "ifc":
            with open(p, "rb") as f:
                if b"ISO-10303-21" not in f.read(200): ok, why = False, "not an IFC (STEP) file"
        elif ok and ext == "py":
            compile(open(p).read(), p, "exec")
    except Exception as e:
        ok, why = False, type(e).__name__ + ": " + str(e)[:120]
    r["ok"], r["why"] = ok, why
    return r
paths = json.loads(sys.argv[1]); names = json.loads(sys.argv[2]); roots = json.loads(sys.argv[3])
res = [check(p) for p in paths]
found = {}
for n in names:
    hits, seen = [], 0
    for root in roots:
        for a, ds, fs in os.walk(root):
            ds[:] = [d for d in ds if d not in ("node_modules", ".git", "__pycache__", "site-packages")]
            seen += 1
            if n in fs: hits.append(os.path.join(a, n))
            if len(hits) > 5 or seen > 20000: break
    found[n] = hits[:5]
print(json.dumps({"paths": res, "names": found}))
'''


def check_command(paths: list[str], names: list[str], roots: list[str]) -> str:
  return ("python3 - " + " ".join(shlex.quote(json.dumps(x)) for x in (paths, names, roots))
          + " <<'PLE_EOF'\n" + CHECK_SNIPPET + "\nPLE_EOF")


class Targets:
  """Deliverable candidates: mentioned paths that did NOT exist at task start, plus
  output-looking paths/dirs, plus bare filenames to locate later."""

  def __init__(self, instruction: str, workdir: str):
    self.workdir = workdir
    self.paths = extract_paths(instruction)
    self.names = extract_names(instruction)
    self.initial: dict[str, dict] = {}
    self.targets: list[str] = []

  def baseline(self, report: dict) -> None:
    for r in report.get("paths", []):
      self.initial[r["path"]] = r
    self.targets = []
    for p in self.paths:
      r = self.initial.get(p, {})
      new = not r.get("exists")
      outputish = bool(_OUTPUT_HINT.search(p))
      # an existing input file is not a deliverable; an output dir that exists is (must be filled)
      if r.get("kind") == "dir" and r.get("exists") and not outputish:
        continue
      if r.get("kind") == "file" and r.get("exists") and not outputish:
        continue
      if new or outputish:
        self.targets.append(p)
    self.initial_names = {n: hits for n, hits in report.get("names", {}).items()}

  def roots(self) -> list[str]:
    rs = {self.workdir}
    for p in self.paths:
      top = "/" + p.strip("/").split("/")[0]
      if top not in ("/", "/usr", "/etc", "/tmp"):
        rs.add(top)
    return sorted(rs)

  def issues(self, report: dict) -> list[str]:
    out = []
    by = {r["path"]: r for r in report.get("paths", [])}
    for p in self.targets:
      r = by.get(p, {})
      before = self.initial.get(p, {})
      if r.get("kind") == "dir":
        if not r.get("exists"):
          out.append(f"{p} does not exist (the task names it as an output location).")
        elif not r.get("ok") or (before.get("exists") and r.get("n_files", 0) <= before.get("n_files", 0)
                                 and _OUTPUT_HINT.search(p)):
          out.append(f"{p} has no new files in it yet.")
      elif not r.get("exists"):
        out.append(f"{p} has not been created.")
      elif not r.get("ok"):
        out.append(f"{p} is not usable: {r.get('why')}.")
    for n, hits in report.get("names", {}).items():
      if not hits and not self.initial_names.get(n):
        if not any(t.endswith("/" + n) for t in self.targets):
          out.append(f"no file named {n} exists anywhere under {', '.join(self.roots())}.")
    return out


class Controller:
  """H5: loop detection and write-early nudges, appended to tool results."""

  def __init__(self, total_sec: float | None):
    self.total = total_sec
    self.recent: list[str] = []
    self.wrote = False
    self.nudged_write = False
    self.loop_warned: set[str] = set()

  def observe(self, name: str, args: dict, targets: list[str]) -> None:
    if name in ("write_file", "edit_file"):
      self.wrote = True
    if name == "bash":
      cmd = re.sub(r"\s+", " ", str(args.get("command", "")))[:300]
      self.recent = (self.recent + [cmd])[-12:]
      if any(t.rstrip("/") in cmd for t in targets) and re.search(r"(>|zip|save|write|to_excel|\.save\()", cmd):
        self.wrote = True

  def note(self, left: float | None) -> str:
    msgs = []
    if self.recent:
      last = self.recent[-1]
      if self.recent.count(last) >= LOOP_REPEATS and last not in self.loop_warned:
        self.loop_warned.add(last)
        msgs.append("You have run this same command several times with no new progress. Change approach: "
                    "inspect the error, try a different method, or move on to the next deliverable.")
    if (self.total and left is not None and not self.wrote and not self.nudged_write
        and (self.total - left) / self.total > WRITE_EARLY_FRAC):
      self.nudged_write = True
      msgs.append("A large part of the time is used and no deliverable has been written yet. Write a "
                  "complete first version of every requested deliverable now, then refine it.")
    return ("\n[controller] " + " ".join(msgs)) if msgs else ""


# ------------------------------------------------------------------ H4 checklist, H3 verifier
CHECKLIST = os.environ.get("PLE_CHECKLIST", "0") == "1"
VERIFY = os.environ.get("PLE_VERIFY", "0") == "1"

CHECKLIST_PROMPT = """Read the task below and extract every explicit requirement as a numbered checklist. \
Include: each deliverable (exact path, file name, format), each quantity or result to compute or report, \
each standard/code or method the task requires, each constraint or acceptance criterion, and each required \
section, table or field. One short line per item, quoting exact paths and names. Do not solve the task.

TASK:
{task}"""

CHECKLIST_REVIEW = """Before finishing, go through the requirement checklist item by item and check each \
against the files you produced (open them again). If any item is missing, wrong or only partly done, fix \
it now. Then answer with your final summary.

CHECKLIST:
{checklist}"""

VERIFY_SYSTEM = """You are an independent checking engineer. You did not do this work. You receive the \
task and the text of the deliverables. Recompute every key number you can from the inputs stated in the \
task and deliverables (show the short calculation), check units and unit conversions, check that each \
required item is present, and check internal consistency (the same quantity must have the same value \
everywhere). Report ONLY concrete, checkable problems."""

VERIFY_USER = """TASK:
{task}

DELIVERABLES (text extracted from the files):
{deliverables}

List the problems as a numbered list, each with: where it is, what is wrong, what the correct value or \
content should be. If you find no concrete problem, answer exactly: NO PROBLEMS FOUND"""

VERIFY_FEEDBACK = """An independent checker reviewed your deliverables and reported the issues below. For \
each one, verify it yourself (it can be wrong). Fix the ones that are real, in the files, then answer with \
your final summary.

{report}"""


def clip_mid(text: str, n: int) -> str:
  return text if len(text) <= n else text[: n // 2] + "\n...[omitted]...\n" + text[-n // 2:]
