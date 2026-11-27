"""Structural summary of the dataset (runs on Kaggle). Globals ROOT, OUT are injected.

Records layout only: task.toml tables, environment build steps, compose files,
test file names, grader invocation lines, sizes. No instructions, rubrics, answers.
"""
import json, os, re, tomllib
from pathlib import Path

ROOT = Path(globals().get("ROOT", "/kaggle/tmp/ple-data"))
OUT = Path(globals().get("OUT", "/kaggle/working/out"))
summ = {"top_level": sorted(os.listdir(ROOT)), "tasks": {}}
for d in sorted(p.parent for p in ROOT.glob("tasks/*/task.toml")):
  info = {}
  try:
    tt = tomllib.loads((d / "task.toml").read_text())
    info["toml"] = {k: v for k, v in tt.items() if k != "metadata"}
    info["meta"] = {k: v for k, v in (tt.get("metadata") or {}).items()
                    if not isinstance(v, str) or len(v) < 120}
  except Exception as e:
    info["toml_error"] = str(e)
  info["top_files"] = sorted(os.listdir(d))
  env = d / "environment"
  if env.exists():
    files = [p for p in env.rglob("*") if p.is_file()]
    info["env_n_files"], info["env_mb"] = len(files), round(sum(p.stat().st_size for p in files) / 1e6, 1)
    ext = {}
    for p in files:
      ext[p.suffix.lower()] = ext.get(p.suffix.lower(), 0) + 1
    info["env_ext"] = ext
    info["env_dirs_l2"] = sorted({"/".join(p.relative_to(env).parts[:2]) for p in files})[:30]
    df = env / "Dockerfile"
    if df.exists():
      info["dockerfile"] = [l.strip()[:300] for l in re.sub(r"\\\n", " ", df.read_text()).splitlines()
                            if l.strip() and not l.strip().startswith("#")][:50]
    info["compose"] = {c.name: c.read_text()[:2500] for c in env.glob("*compose*.y*ml")}
  tests = d / "tests"
  if tests.exists():
    info["tests_files"] = sorted(str(p.relative_to(tests)) for p in tests.rglob("*") if p.is_file())[:40]
    ts = tests / "test.sh"
    if ts.exists():
      info["test_sh"] = [l for l in ts.read_text().splitlines() if l.strip()][:40]
  summ["tasks"][d.name] = info
summ["other_dirs"] = {p.name: sorted(os.listdir(p))[:40] for p in ROOT.iterdir()
                      if p.is_dir() and p.name not in ("tasks", ".cache", ".git")}
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "dataset_structure.json").write_text(json.dumps(summ, indent=1, default=str))
print("structure: tasks =", len(summ["tasks"]))
