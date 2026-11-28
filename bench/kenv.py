"""Helpers that run on the Kaggle VM: model serving, dataset download, harness venvs.

Nothing here runs on the developer's machine.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

TMP = Path(os.environ.get("PLE_TMP", "/kaggle/tmp"))
OUT = Path(os.environ.get("PLE_OUT", "/kaggle/working/out"))
DATA = TMP / "ple-data"          # never under /kaggle/working (outputs are downloadable)
OLLAMA = "http://127.0.0.1:11434"


def sh(cmd: str, check: bool = False, timeout: int | None = None, quiet: bool = False) -> tuple[int, str]:
  p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=timeout)
  out = (p.stdout or "") + (p.stderr or "")
  if not quiet:
    print(f"$ {cmd[:200]}\n{out[-1500:]}", flush=True)
  if check and p.returncode:
    raise RuntimeError(f"failed ({p.returncode}): {cmd}")
  return p.returncode, out


def secret(name: str) -> str | None:
  if os.environ.get(name):
    return os.environ[name]
  try:
    from kaggle_secrets import UserSecretsClient  # type: ignore
    return UserSecretsClient().get_secret(name)
  except Exception:  # noqa: BLE001
    return None


class GPUClock:
  """Logs GPU wall-time used by phases, for STATUS.md accounting."""

  def __init__(self):
    self.t0 = time.time()
    self.phases: list[dict] = []

  def mark(self, name: str, t_start: float):
    self.phases.append({"phase": name, "sec": round(time.time() - t_start, 1)})
    self.save()

  def save(self):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "timing.json").write_text(json.dumps(
        {"total_sec": round(time.time() - self.t0, 1), "phases": self.phases}, indent=1))


# ---------------------------------------------------------------- models (Ollama)

def ollama_install(ctx: int = 32768, parallel: int = 2) -> None:
  _SERVE_ARGS.update(ctx=ctx, parallel=parallel)
  if sh("command -v ollama", quiet=True)[0] != 0:
    sh("apt-get -qq update >/dev/null 2>&1; apt-get -qq install -y zstd pciutils lshw >/dev/null 2>&1; "
       "curl -fsSL https://ollama.com/install.sh | sh", timeout=900)
  env = {**os.environ, "OLLAMA_HOST": "127.0.0.1:11434", "OLLAMA_CONTEXT_LENGTH": str(ctx),
         "OLLAMA_NUM_PARALLEL": str(parallel), "OLLAMA_KEEP_ALIVE": "-1",
         "OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0",
         "OLLAMA_SCHED_SPREAD": "1"}
  OUT.mkdir(parents=True, exist_ok=True)
  subprocess.Popen(["ollama", "serve"], env=env, stdout=(OUT / "ollama.log").open("a"),
                   stderr=subprocess.STDOUT, start_new_session=True)
  for _ in range(60):
    try:
      urllib.request.urlopen(OLLAMA + "/api/version", timeout=2)
      break
    except Exception:  # noqa: BLE001
      time.sleep(1)
  sh("ollama --version")


def ollama_restart(ctx: int, parallel: int) -> None:
  sh("pkill -f 'ollama serve' || true; sleep 3", quiet=True)
  ollama_install(ctx, parallel)


def ollama_alive() -> bool:
  try:
    urllib.request.urlopen(OLLAMA + "/api/version", timeout=3)
    return True
  except Exception:  # noqa: BLE001
    return False


_SERVE_ARGS = {"ctx": 32768, "parallel": 2}


def ensure_ollama(tag: str | None = None) -> str | None:
  """R002a: the server died mid-run (no crash in its log) and every later trial failed.
  If it is down, record memory/kernel hints, restart it and re-warm `tag`. Returns a note."""
  if ollama_alive():
    return None
  _, hint = sh("free -m | sed -n 2p; dmesg 2>/dev/null | grep -i -E 'killed|oom' | tail -3", quiet=True)
  ollama_restart(**_SERVE_ARGS)
  ok = ollama_alive()
  if ok and tag:
    try:
      chat(tag, [{"role": "user", "content": "Say OK."}], max_tokens=50, timeout=1200)
    except Exception as e:  # noqa: BLE001
      hint += f" warm-up failed: {e!r}"
  return f"ollama was down; restarted ok={ok}; {hint.strip()}"[:400]


def ollama_pull(tag: str) -> bool:
  code, out = sh(f"ollama pull {tag} 2>&1 | tail -2", timeout=3600)
  return code == 0 and "error" not in out.lower()


def ollama_unload_all() -> None:
  code, out = sh("ollama ps | tail -n +2 | awk '{print $1}'", quiet=True)
  for m in out.split():
    sh(f"ollama stop {m}", quiet=True)


def chat(model: str, messages: list, tools: list | None = None, max_tokens: int = 512,
         timeout: int = 900, extra: dict | None = None) -> dict:
  body = {"model": model, "messages": messages, "max_tokens": max_tokens}
  if tools:
    body["tools"] = tools
  body.update(extra or {})
  req = urllib.request.Request(OLLAMA + "/v1/chat/completions", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json",
                                        "Authorization": "Bearer local"})
  t = time.time()
  with urllib.request.urlopen(req, timeout=timeout) as r:
    resp = json.loads(r.read())
  resp["_sec"] = round(time.time() - t, 2)
  return resp


def model_env(tag: str, api_name: str) -> dict:
  """Env vars a harness sees, mimicking the competition's injected variables."""
  base = OLLAMA + "/v1"
  return {"MODEL_API": api_name, "MODEL_NAME": tag, "MODEL_BASE_URL": base,
          "MODEL_API_KEY": "local", "OPENAI_BASE_URL": base, "OPENAI_API_KEY": "local"}


# ---------------------------------------------------------------- dataset

def download_dataset(revision: str | None = None, allow: list[str] | None = None) -> Path:
  tok = secret("HF_TOKEN")
  if not tok:
    raise RuntimeError("HF_TOKEN secret is not attached to this notebook")
  sh("pip -q install -U 'huggingface_hub>=0.30' >/dev/null 2>&1", quiet=True)
  os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")  # keep Kaggle logs readable
  from huggingface_hub import snapshot_download  # type: ignore
  p = snapshot_download("google/physical-engineerings-last-exam", repo_type="dataset",
                        revision=revision, local_dir=str(DATA), token=tok,
                        allow_patterns=allow, max_workers=8)
  return Path(p)


# ---------------------------------------------------------------- harness venvs

def harness_venv(src: Path) -> Path:
  """Creates a venv for a harness folder from its requirements.txt; returns python path."""
  venv = TMP / "venvs" / src.name
  py = venv / "bin" / "python"
  if py.exists():
    return py
  sh("command -v uv >/dev/null || pip -q install uv", quiet=True)
  sh(f"uv venv -q --python 3.12 {venv} && uv pip install -q --python {py} -r {src}/requirements.txt",
     check=True, timeout=900)
  return py
