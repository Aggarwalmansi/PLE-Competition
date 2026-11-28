"""Emulates a Harbor task container and verifier on the Kaggle VM (no Docker).

setup(task_dir): wipe previous task state, replay environment/Dockerfile (ENV, ARG,
WORKDIR, COPY/ADD, RUN) as root on the VM. grade(task_dir): copy tests/ to /tests,
run tests/test.sh, read /logs/verifier/reward.{txt,json}, normalize by reward_scale.

Developer-side only: the harness never sees anything here.
"""

from __future__ import annotations

import glob
import json
import os
import re
import shlex
import shutil
import subprocess
import tarfile
import time
import tomllib
from pathlib import Path

from bench.slots import Slot

ALWAYS_WIPE = ["/app", "/filesystem", "/logs", "/tests", "/solution", "/output", "/workspace", "/data"]
_LN = re.compile(r"^ln\s+-[sfnT]*s[sfnT]*\s+(/\S+)\s+(/\S+)$")


def _rm(p: str) -> None:
  """Removes a file, symlink (without following it) or directory tree."""
  if os.path.islink(p) or os.path.isfile(p):
    os.unlink(p)
  elif os.path.isdir(p):
    shutil.rmtree(p, ignore_errors=True)


def parse_dockerfile(text: str) -> list[str]:
  """Logical Dockerfile instructions; RUN heredocs (<<EOF ... EOF) kept as one block."""
  grouped, buf, end = [], [], None
  for raw in text.splitlines():
    if end is not None:
      buf.append(raw)
      if raw.strip() == end:
        grouped.append("\n".join(buf))
        buf, end = [], None
      continue
    m = re.search(r"<<-?\s*['\"]?(\w+)['\"]?", raw)
    if m and raw.strip().upper().startswith("RUN"):
      buf, end = [raw], m.group(1)
      continue
    grouped.append(raw)
  if buf:
    grouped.append("\n".join(buf))
  return _merge(grouped)


def _merge(lines: list[str]) -> list[str]:
  out, cur = [], ""
  for l in lines:
    if "\n" in l:  # heredoc block
      if cur:
        out.append(cur.strip())
        cur = ""
      out.append(l)
      continue
    s = l.rstrip()
    if s.endswith("\\"):
      cur += s[:-1] + " "
      continue
    cur += s
    if cur.strip() and not cur.strip().startswith("#"):
      out.append(cur.strip())
    cur = ""
  if cur.strip():
    out.append(cur.strip())
  return out


class TaskEnv:
  def __init__(self, task_dir: Path, log: Path, slot: Slot | None = None):
    self.slot = slot or Slot(None, Path('/'))
    self.H = self.slot.host
    self.dir = Path(task_dir)
    self.log = log
    self.env: dict[str, str] = {}
    self.workdir = "/app"
    self.created: set[str] = set()
    self.toml = tomllib.loads((self.dir / "task.toml").read_text())
    self.meta = self.toml.get("metadata") or {}

  @property
  def instruction(self) -> str:
    return (self.dir / "instruction.md").read_text()

  @property
  def reward_scale(self) -> float:
    v = self.meta.get("reward_scale", self.toml.get("reward_scale", 1)) or 1
    return float(v)

  @property
  def has_compose(self) -> bool:
    e = self.dir / "environment"
    return any(e.glob("*compose*.y*ml"))

  def _w(self, s: str) -> None:
    with self.log.open("a") as f:
      f.write(s.rstrip() + "\n")

  def sh(self, cmd: str, timeout: int = 1800, cwd: str | None = None) -> int:
    env = {**os.environ, **self.env, "DEBIAN_FRONTEND": "noninteractive"}
    for k in list(env):
      if k.endswith("_API_KEY") or k == "HF_TOKEN":
        env.pop(k)
    t = time.time()
    try:
      p = subprocess.run(self.slot.argv(cmd, cwd or "/"), env=env, capture_output=True,
                         text=True, timeout=timeout)
      code, out = p.returncode, (p.stdout + p.stderr)
    except subprocess.TimeoutExpired:
      code, out = 124, "TIMEOUT"
    self._w(f"$ {cmd[:300]}\n[exit {code}, {time.time()-t:.0f}s]\n{out[-1500:]}")
    return code

  def wipe(self) -> None:
    if self.slot.isolated:
      self.slot.reset()
      return
    for p in ALWAYS_WIPE + sorted(self.created):
      if p in ("/", "/usr", "/etc", "/root", "/tmp", "/kaggle", "/opt", "/var", "/home", "/bin", "/lib"):
        continue
      _rm(p)  # R002a: a dangling /filesystem symlink survived rmtree and broke later tasks

  def _link(self, src: str, dst: str) -> bool:
    """`ln -s SRC DST` done on host paths, so it also works inside a proot slot where
    DST is a pre-created bind folder (plain ln would put the link inside it)."""
    hs, hd = self.H(src), self.H(dst)
    if os.path.isdir(hd) and not os.path.islink(hd) and os.listdir(hd):
      return False  # non-empty real folder: let bash decide (same as Docker would fail)
    if os.path.lexists(hd):
      _rm(hd)
    os.makedirs(os.path.dirname(hd) or "/", exist_ok=True)
    os.symlink(hs, hd)
    top = "/" + dst.strip("/").split("/")[0]
    self.created.add(top)
    return True

  def _copy(self, args: list[str], ctx: Path) -> None:
    args = [a for a in args if not a.startswith("--")]
    if len(args) < 2:
      return
    *srcs, dst = args
    dst = self._abs(self._expand(dst))
    cdst = dst
    dst = self.H(dst) + ('/' if cdst.endswith('/') else '')
    many = len(srcs) > 1 or any(ch in s for s in srcs for ch in "*?")
    for s in srcs:
      matches = glob.glob(str(ctx / self._expand(s))) or []
      for m in matches:
        mp = Path(m)
        if mp.is_dir():
          shutil.copytree(mp, dst, dirs_exist_ok=True)
        else:
          target = Path(dst) / mp.name if (dst.endswith("/") or many or Path(dst).is_dir()) else Path(dst)
          target.parent.mkdir(parents=True, exist_ok=True)
          if mp.suffix in (".gz", ".tgz", ".tar", ".xz") and "ADD" in self._cur and tarfile.is_tarfile(mp):
            with tarfile.open(mp) as tf:
              tf.extractall(dst)
          else:
            shutil.copy2(mp, target)
    top = "/" + cdst.strip("/").split("/")[0]
    self.created.add(top)

  def _expand(self, s: str) -> str:
    return re.sub(r"\$\{?(\w+)\}?", lambda m: self.env.get(m.group(1), m.group(0)), s)

  def _abs(self, p: str) -> str:
    return p if p.startswith("/") else os.path.join(self.workdir, p)

  def replay(self, dockerfile: Path, ctx: Path) -> dict:
    stats = {"run_ok": 0, "run_fail": 0, "copy": 0, "from": [], "skipped": []}
    if not dockerfile.exists():
      return stats
    self._cur = ""
    for line in parse_dockerfile(dockerfile.read_text()):
      kw, _, rest = line.partition(" ")
      kw = kw.upper()
      self._cur = kw
      if kw == "FROM":
        stats["from"].append(rest)
      elif kw in ("ENV", "ARG"):
        if "=" in rest:
          for tok in shlex.split(rest):
            if "=" in tok:
              k, v = tok.split("=", 1)
              if kw == "ENV" or k not in self.env:
                self.env[k] = self._expand(v)
        elif kw == "ENV":
          k, _, v = rest.partition(" ")
          self.env[k] = self._expand(v.strip())
      elif kw == "WORKDIR":
        self.workdir = self._abs(self._expand(rest.strip()))
        os.makedirs(self.H(self.workdir), exist_ok=True)
        self.created.add("/" + self.workdir.strip("/").split("/")[0])
      elif kw in ("COPY", "ADD"):
        try:
          parts = json.loads(rest) if rest.startswith("[") else shlex.split(rest)
          if any(p.startswith("--from") for p in parts):
            stats["skipped"].append(line[:200])
            continue
          self._copy(parts, ctx)
          stats["copy"] += 1
        except Exception as e:  # noqa: BLE001
          stats["skipped"].append(f"{line[:150]} -> {e}")
      elif kw == "RUN":
        cmd = rest
        if cmd.startswith("["):
          try:
            cmd = " ".join(shlex.quote(c) for c in json.loads(cmd))
          except Exception:  # noqa: BLE001
            pass
        cmd = re.sub(r"^--mount=\S+\s*", "", cmd)
        if "\n" in line:  # heredoc
          body = line.split(" ", 1)[1]
          if body.lstrip().startswith("<<"):  # RUN <<EOF script EOF -> run the script
            cmd = "\n".join(body.splitlines()[1:-1])
          else:                                # RUN cat <<EOF > f ... -> bash handles it
            cmd = body
        parts = [c.strip() for c in cmd.split("&&")] if "ln " in cmd and "\n" not in cmd else [cmd]
        rest, code = [], 0
        cwd = self.workdir if os.path.isdir(self.H(self.workdir)) else "/"
        for c in parts:
          m = _LN.match(c)
          if m:
            if rest:
              code = self.sh(" && ".join(rest), cwd=cwd)
              rest = []
              if code:
                break
            if self._link(m.group(1), m.group(2)):
              self._w(f"$ {c}  [native symlink]")
              continue
          rest.append(c)
        if rest and not code:
          code = self.sh(" && ".join(rest), cwd=cwd)
        stats["run_ok" if code == 0 else "run_fail"] += 1
      elif kw == "USER":
        stats["skipped"].append(line[:100])  # everything runs as root here
      # CMD/ENTRYPOINT/EXPOSE/LABEL/HEALTHCHECK: not needed
    return stats

  def setup(self) -> dict:
    self.wipe()
    os.makedirs(self.H("/logs/agent"), exist_ok=True)
    os.makedirs(self.H("/logs/verifier"), exist_ok=True)
    e = self.dir / "environment"
    st = self.replay(e / "Dockerfile", e)
    os.makedirs(self.H(self.workdir), exist_ok=True)
    return st

  # ------------------------------------------------------------------ grading
  def snapshot(self, deliverables: list[str], dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest, "w:gz") as tf:
      for d in deliverables:
        if os.path.exists(self.H(d.rstrip("/"))):
          tf.add(self.H(d.rstrip("/")), arcname=d.rstrip("/").lstrip("/"))

  def restore(self, snap: Path) -> None:
    if snap.exists():
      with tarfile.open(snap) as tf:
        tf.extractall(str(self.slot.root) if self.slot.isolated else "/")

  def write_final(self, final_message: str, harness: str) -> None:
    os.makedirs(self.H("/logs/agent"), exist_ok=True)
    Path(self.H("/logs/agent/final_message.md")).write_text(final_message)
    Path(self.H(f"/logs/agent/{harness}.txt")).write_text(
        json.dumps({"type": "result", "result": final_message}) + "\n")
    Path(self.H("/logs/agent/trajectory.json")).write_text(json.dumps({
        "schema_version": "ATIF-v1.7", "session_id": harness,
        "agent": {"name": harness, "version": "", "model_name": ""},
        "steps": [{"step_id": 1, "source": "user", "message": "task"},
                  {"step_id": 2, "source": "agent", "message": final_message}]}))

  def grade(self, judge_env: dict, timeout: int = 2400) -> dict:
    shutil.rmtree(self.H("/tests"), ignore_errors=True)
    shutil.copytree(self.dir / "tests", self.H("/tests"))
    shutil.rmtree(self.H("/logs/verifier"), ignore_errors=True)
    os.makedirs(self.H("/logs/verifier"), exist_ok=True)
    tdf = self.dir / "tests" / "Dockerfile"
    if tdf.exists():
      self.replay(tdf, self.dir / "tests")
    saved = dict(self.env)
    self.env.update(judge_env)
    t = time.time()
    code = self.sh("bash /tests/test.sh", timeout=timeout, cwd="/tests")
    self.env = saved
    out = {"test_exit": code, "grade_sec": round(time.time() - t, 1)}
    reward = None
    rj, rt = Path(self.H("/logs/verifier/reward.json")), Path(self.H("/logs/verifier/reward.txt"))
    try:
      if rj.exists():
        d = json.loads(rj.read_text())
        reward = d.get("reward", next(iter(d.values()))) if isinstance(d, dict) else float(d)
      elif rt.exists():
        reward = float(rt.read_text().strip().split()[0])
    except Exception as e:  # noqa: BLE001
      out["reward_parse_error"] = repr(e)[:200]
    out["grader_failed"] = Path(self.H("/logs/verifier/GRADER_FAILED.txt")).exists()
    out["reward_raw"] = reward
    out["score"] = None if reward is None else round(float(reward) / self.reward_scale, 4)
    gj = Path(self.H("/logs/verifier/grade.json"))
    if gj.exists():
      out["grade_json"] = gj.read_text()[:4000]
    return out
