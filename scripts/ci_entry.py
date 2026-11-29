"""Builds the entry folder for a CI eval run: copies the harness, applies dev-only settings
(gemini/<model>, time cap, pacing, component flags) to submission.yaml, commits it as its own
git repo (eval/run.py requires one). Usage: ci_entry.py <harness-repo> <entry-dir>; reads CFG."""
import json, os, shutil, subprocess, sys
from pathlib import Path
import yaml

HARNESS_FILES = ["serve.py", "taskbridge.py", "components.py", "doctools.py",
                 "requirements.txt", "submission.yaml"]


def main(repo: str, dst: str) -> None:
  cfg = json.loads(os.environ["CFG"])
  src, out = Path(repo) / cfg["entry_dir"], Path(dst)
  if cfg["entry_dir"] in (".", ""):
    out.mkdir(parents=True)
    for f in HARNESS_FILES + [p.name for p in Path(repo).glob("*.py") if p.name not in HARNESS_FILES]:
      shutil.copy(Path(repo) / f, out / f)
  else:
    shutil.copytree(src, out, ignore=shutil.ignore_patterns("artifacts", "__pycache__"))
  sub = yaml.safe_load((out / "submission.yaml").read_text())
  sub["model_api"] = f"gemini/{cfg['model']}"  # dev runs only; never committed
  env = {str(k): str(v) for k, v in (sub.get("env") or {}).items()}
  env.update({str(k): str(v) for k, v in (cfg.get("harness_env") or {}).items()})
  if int(cfg.get("time_cap_sec") or 0) > 0:
    env["PLE_TIME_CAP_SEC"] = str(int(cfg["time_cap_sec"]))
  if float(cfg.get("min_call_interval_sec") or 0) > 0:
    env["MIN_CALL_INTERVAL_SEC"] = str(cfg["min_call_interval_sec"])
  if env:
    sub["env"] = env
  (out / "submission.yaml").write_text(yaml.safe_dump(sub, sort_keys=False))
  print("entry:", sorted(p.name for p in out.iterdir()), "| model_api:", sub["model_api"],
        "| env:", sorted(env))
  g = ["git", "-C", str(out)]
  subprocess.run(g + ["init", "-q"], check=True)
  subprocess.run(g + ["add", "-A"], check=True)
  subprocess.run(g + ["-c", "user.name=ci", "-c", "user.email=ci@localhost", "commit", "-qm", "entry"], check=True)


if __name__ == "__main__":
  main(sys.argv[1], sys.argv[2])
