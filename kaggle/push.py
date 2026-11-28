"""Pack ple-agent sources into a Kaggle notebook and push it (runs on the dev machine).

Usage:  python kaggle/push.py jobs/R001_recon.py [--no-run]

The notebook unpacks the sources to /kaggle/tmp/src and runs the job script there.
Nothing secret is embedded: HF_TOKEN is read on Kaggle from the notebook's secrets.
"""

import argparse
import base64
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KERNEL = "mansiaggarwal88/ple-competition-workspace"
INCLUDE = ["bench", "jobs", "baselines", "harness", "scripts", "requirements.txt", "submission.yaml"]
# every top-level module of the harness (R003 lost a night because doctools.py was not listed)
INCLUDE += sorted(p.name for p in ROOT.glob("*.py"))
SKIP = {"__pycache__", ".DS_Store", "artifacts", "runs"}


def pack() -> str:
  buf = io.BytesIO()
  with tarfile.open(fileobj=buf, mode="w:gz") as tar:
    for name in INCLUDE:
      p = ROOT / name
      if p.exists():
        tar.add(p, arcname=name, filter=lambda ti: None if set(Path(ti.name).parts) & SKIP else ti)
  return base64.b64encode(buf.getvalue()).decode()


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("job")
  ap.add_argument("--no-run", action="store_true")
  a = ap.parse_args()
  job = Path(a.job)
  blob = pack()
  cell1 = ("import base64, io, tarfile, os, shutil\n"
           "shutil.rmtree('/kaggle/tmp/src', ignore_errors=True); os.makedirs('/kaggle/tmp/src')\n"
           f"blob = '{blob}'\n"
           "tarfile.open(fileobj=io.BytesIO(base64.b64decode(blob)), mode='r:gz').extractall('/kaggle/tmp/src')\n"
           "print(os.listdir('/kaggle/tmp/src'))\n")
  cell2 = ("import subprocess, sys, os\n"
           "env = dict(os.environ)\n"
           "print('secrets token env present:', bool(os.environ.get('KAGGLE_USER_SECRETS_TOKEN')))\n"
           "try:\n"
           "    from kaggle_secrets import UserSecretsClient\n"
           "    env['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')\n"
           "    print('HF_TOKEN read in kernel: True')\n"
           "except Exception as e:\n"
           "    print('HF_TOKEN read in kernel failed:', type(e).__name__)\n"
           f"r = subprocess.run([sys.executable, '-u', '/kaggle/tmp/src/{job.as_posix()}'], cwd='/kaggle/tmp/src', env=env)\n"
           "print('JOB EXIT', r.returncode)\n")
  nb = {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                   "source": c} for c in (cell1, cell2)],
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
        "nbformat": 4, "nbformat_minor": 5}
  d = ROOT / ".kbuild"
  d.mkdir(exist_ok=True)
  (d / "ple-competition-workspace.ipynb").write_text(json.dumps(nb))
  meta = {"id": KERNEL, "title": "PLE-Competition-Workspace", "code_file": "ple-competition-workspace.ipynb",
          "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
          "enable_tpu": False, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
          "dataset_sources": [], "kernel_sources": [], "competition_sources": [], "model_sources": []}
  (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
  kag = ROOT.parent / ".venv" / "bin" / "kaggle"
  cmd = [str(kag), "kernels", "push", "-p", str(d), "--accelerator", "NvidiaTeslaT4"]
  if a.no_run:
    cmd.append("--no-run")
  print(" ".join(cmd), f"(payload {len(blob)//1024} KB)")
  sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
  main()
