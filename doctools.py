"""Harness-side document and calculation tools (run in the serve container, not the task
container, so they work even when the task image lacks python-docx/pypdf/pint).

  PLE_DOCS=1  H6: read_document / write_document (docx, xlsx, pdf, csv, md, txt)
  PLE_CALC=1  H2: calc - run a short Python snippet with pint units, numpy, math

Generic engineering-document plumbing only; nothing task-specific.
"""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
import tempfile

DOCS = os.environ.get("PLE_DOCS", "0") == "1"
CALC = os.environ.get("PLE_CALC", "0") == "1"
MAX_CHARS = 60_000


# ------------------------------------------------------------------ reading
def read_bytes(name: str, data: bytes, max_chars: int = MAX_CHARS) -> str:
  ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
  try:
    if ext == "docx":
      return _clip(_docx_text(data), max_chars)
    if ext in ("xlsx", "xlsm"):
      return _clip(_xlsx_text(data), max_chars)
    if ext == "pdf":
      return _clip(_pdf_text(data), max_chars)
    if ext == "pptx":
      return _clip(_pptx_text(data), max_chars)
    if ext == "zip":
      return _clip(_zip_text(data, max_chars), max_chars)
  except Exception as e:  # noqa: BLE001
    return f"error: could not parse {name} as .{ext}: {type(e).__name__}: {e}"[:500]
  if b"\0" in data[:4096]:
    return f"{name} is binary ({len(data)} bytes) and not a supported document type."
  return _clip(data.decode("utf-8", "replace"), max_chars)


def _zip_text(data: bytes, max_chars: int) -> str:
  import zipfile
  z = zipfile.ZipFile(io.BytesIO(data))
  names = z.namelist()
  out = [f"zip with {len(names)} entries: " + ", ".join(names[:80])]
  budget = max_chars
  for n in names:
    if n.endswith("/") or budget <= 0:
      continue
    ext = n.rsplit(".", 1)[-1].lower() if "." in n else ""
    if ext in ("docx", "xlsx", "xlsm", "pdf", "pptx", "md", "txt", "csv", "json", "yaml", "yml", "html", "xml", "py"):
      t = read_bytes(n, z.read(n), min(budget, 20_000))
      out.append(f"=== {n} ===\n{t}")
      budget -= len(t)
  return "\n".join(out)


def _clip(t: str, n: int) -> str:
  return t if len(t) <= n else t[: n // 2] + f"\n...[{len(t) - n} chars omitted]...\n" + t[-n // 2:]


def _docx_text(data: bytes) -> str:
  import docx  # type: ignore
  d = docx.Document(io.BytesIO(data))
  out = []
  body = d.element.body
  for child in body.iterchildren():
    tag = child.tag.rsplit("}", 1)[-1]
    if tag == "p":
      p = docx.text.paragraph.Paragraph(child, d)
      style = (p.style.name or "") if p.style is not None else ""
      txt = p.text.strip()
      if txt:
        out.append(("#" * int(style[-1]) + " " if style.startswith("Heading") and style[-1:].isdigit() else "") + txt)
    elif tag == "tbl":
      t = docx.table.Table(child, d)
      for r in t.rows:
        out.append("| " + " | ".join(c.text.strip().replace("\n", " ") for c in r.cells) + " |")
      out.append("")
  return "\n".join(out)


def _xlsx_text(data: bytes, max_rows: int = 400) -> str:
  import openpyxl  # type: ignore
  wb_f = openpyxl.load_workbook(io.BytesIO(data), data_only=False, read_only=True)
  wb_v = openpyxl.load_workbook(io.BytesIO(data), data_only=True, read_only=True)
  out = []
  for ws in wb_f.worksheets:
    wv = wb_v[ws.title]
    out.append(f"## sheet {ws.title!r}")
    for i, (rf, rv) in enumerate(zip(ws.iter_rows(), wv.iter_rows())):
      if i >= max_rows:
        out.append(f"... more rows omitted")
        break
      cells = []
      for cf, cv in zip(rf, rv):
        if cf.value is None:
          continue
        f = cf.value
        v = cv.value
        cells.append(f"{cf.coordinate}={f!r}" + (f" -> {v!r}" if isinstance(f, str) and f.startswith("=") else ""))
      if cells:
        out.append("  ".join(cells))
  return "\n".join(out)


def _pdf_text(data: bytes) -> str:
  import pypdf  # type: ignore
  r = pypdf.PdfReader(io.BytesIO(data))
  return "\n".join(f"--- page {i + 1} ---\n{(p.extract_text() or '').strip()}" for i, p in enumerate(r.pages))


def _pptx_text(data: bytes) -> str:
  import zipfile
  z = zipfile.ZipFile(io.BytesIO(data))
  out = []
  for n in sorted(x for x in z.namelist() if re.match(r"ppt/slides/slide\d+\.xml", x)):
    out.append(f"--- {n} ---\n" + " ".join(re.findall(r"<a:t>([^<]*)</a:t>", z.read(n).decode("utf-8", "replace"))))
  return "\n".join(out)


# ------------------------------------------------------------------ writing
def build_document(name: str, content: str) -> bytes:
  """docx from markdown-like text; xlsx from JSON {sheet: [[cells...], ...]};
  anything else written as UTF-8 text."""
  ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
  if ext == "docx":
    return _md_to_docx(content)
  if ext in ("xlsx", "xlsm"):
    return _json_to_xlsx(content)
  return content.encode("utf-8")


def _md_to_docx(md: str) -> bytes:
  import docx  # type: ignore
  d = docx.Document()
  lines = md.splitlines()
  i = 0
  while i < len(lines):
    line = lines[i].rstrip()
    if line.strip().startswith("|") and line.strip().endswith("|"):
      rows = []
      while i < len(lines) and lines[i].strip().startswith("|"):
        cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
        if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
          rows.append(cells)
        i += 1
      if rows:
        ncol = max(len(r) for r in rows)
        t = d.add_table(rows=len(rows), cols=ncol)
        t.style = "Table Grid"
        for r, row in enumerate(rows):
          for c, val in enumerate(row):
            t.cell(r, c).text = val
            if r == 0:
              for run in t.cell(r, c).paragraphs[0].runs:
                run.bold = True
      continue
    m = re.match(r"^(#{1,6})\s+(.*)", line)
    if m:
      d.add_heading(m.group(2).strip(), level=min(len(m.group(1)), 4))
    elif re.match(r"^\s*[-*]\s+", line):
      _runs(d.add_paragraph(style="List Bullet"), re.sub(r"^\s*[-*]\s+", "", line))
    elif re.match(r"^\s*\d+[.)]\s+", line):
      _runs(d.add_paragraph(style="List Number"), re.sub(r"^\s*\d+[.)]\s+", "", line))
    elif line.strip():
      _runs(d.add_paragraph(), line)
    i += 1
  buf = io.BytesIO()
  d.save(buf)
  return buf.getvalue()


def _runs(p, text: str) -> None:
  for k, part in enumerate(re.split(r"\*\*", text)):
    if part:
      p.add_run(part).bold = bool(k % 2)


def _json_to_xlsx(content: str) -> bytes:
  import openpyxl  # type: ignore
  data = json.loads(content)
  if isinstance(data, list):
    data = {"Sheet1": data}
  wb = openpyxl.Workbook()
  wb.remove(wb.active)
  for title, rows in data.items():
    ws = wb.create_sheet(str(title)[:31])
    for row in rows:
      ws.append(list(row) if isinstance(row, (list, tuple)) else [row])
  buf = io.BytesIO()
  wb.save(buf)
  return buf.getvalue()


# ------------------------------------------------------------------ calc
CALC_PRELUDE = """
import math, json
import numpy as np
try:
    import pint
    ureg = pint.UnitRegistry(); Q_ = ureg.Quantity
except Exception:
    ureg = Q_ = None
"""


def run_calc(code: str, timeout: int = 60) -> str:
  with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
    f.write(CALC_PRELUDE + "\n" + code)
    path = f.name
  try:
    p = subprocess.run([sys.executable, "-I", path], capture_output=True, text=True, timeout=timeout,
                       env={"PATH": os.environ.get("PATH", ""), "HOME": tempfile.gettempdir()})
    out = (p.stdout + ("\n[stderr]\n" + p.stderr[-3000:] if p.returncode else "")).strip()
    return _clip(out or "(no output: print() the values you need)", 20_000)
  except subprocess.TimeoutExpired:
    return f"error: calc timed out after {timeout}s"
  finally:
    os.unlink(path)


def tool_defs(tool) -> list[dict]:
  defs = []
  if DOCS:
    defs.append(tool(
        "read_document",
        "Read a .docx, .xlsx, .pdf or .pptx file from the task container as text (docx headings and "
        "tables, every xlsx cell with its formula and value, pdf text by page). Use it instead of "
        "parsing office files with bash.",
        ["path"], path={"type": "string"}))
    defs.append(tool(
        "write_document",
        "Create a real office document in the task container. For .docx, give Markdown-like text "
        "(# headings, - bullets, 1. lists, **bold**, | pipe | tables |). For .xlsx, give JSON "
        '{"SheetName": [["header", ...], [1, 2, 2], ...]}. Write computed NUMBERS in cells: a '
        'formula cell ("=A2*B2") is saved without a value, so a program reading the workbook '
        "sees it blank; if formulas are wanted, add them in an extra column beside the values. "
        "Other extensions are written as plain text.",
        ["path", "content"], path={"type": "string"}, content={"type": "string"}))
  if CALC:
    defs.append(tool(
        "calc",
        "Run a short Python snippet for engineering arithmetic, outside the task container. "
        "Preloaded: math, numpy as np, pint as ureg/Q_ (e.g. Q_(12,'kN/m')*Q_(6,'m')**2/8). "
        "print() every result. Use it to compute and to double-check numbers and units.",
        ["code"], code={"type": "string"}))
  return defs
