"""R001: recon on the Kaggle VM.

1. Machine probe (GPUs, CPU, RAM, disk, docker, root, isolation tools).
2. Download the dev set from HF (to /kaggle/tmp, never to outputs) and write a
   STRUCTURAL summary (task.toml, environment build steps, compose services, test
   file names, sizes). No instructions, rubrics or answers are copied out.
3. Serve both model families with Ollama; test tool calling and speed.
4. End-to-end smoke: baseline harness <-> minieval <-> model on a trivial task.
"""

import asyncio
import json
import os
import re
import sys
import time
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import kenv, minieval  # noqa: E402

OUT = kenv.OUT
OUT.mkdir(parents=True, exist_ok=True)
SRC = Path(__file__).resolve().parents[1]
clock = kenv.GPUClock()
report: dict = {}


def save():
  (OUT / "recon.json").write_text(json.dumps(report, indent=1, default=str))


# ------------------------------------------------------------------ 1. machine
t = time.time()
probe = {}
for k, c in {
    "gpu": "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader",
    "cpu": "nproc", "mem": "free -g | head -2", "disk": "df -h /kaggle/tmp /kaggle/working / | tail -n +1",
    "whoami": "id", "os": "cat /etc/os-release | head -3", "python": "python3 --version",
    "docker": "command -v docker; docker info 2>&1 | head -3; ls -la /var/run/docker.sock 2>&1",
    "podman": "command -v podman || echo none",
    "unshare_mount": "unshare -m --propagation private bash -c 'mkdir -p /tmp/ua /tmp/ub && mount --bind /tmp/ua /tmp/ub && echo BIND_OK' 2>&1",
    "bwrap": "(command -v bwrap || (apt-get -qq install -y bubblewrap >/dev/null 2>&1; command -v bwrap)) && bwrap --bind / / --bind /tmp /mnt true && echo BWRAP_OK",
    "proot": "(command -v proot || (apt-get -qq install -y proot >/dev/null 2>&1; command -v proot)) && mkdir -p /tmp/pa && proot -b /tmp/pa:/opt/ple_probe bash -c 'test -d /opt/ple_probe && echo PROOT_OK' 2>&1",
    "root_dirs": "mkdir -p /app /filesystem && touch /app/.probe && echo ROOT_PATHS_OK",
    "libreoffice": "command -v soffice libreoffice || echo none",
    "py_pkgs": "python3 -c 'import importlib.util as u;print({m: bool(u.find_spec(m)) for m in [\"docx\",\"openpyxl\",\"pypdf\",\"fitz\",\"ifcopenshell\",\"ezdxf\",\"pandas\",\"numpy\",\"scipy\",\"pint\",\"matplotlib\",\"reportlab\"]})'",
    "hf_token_present": "python3 -c \"import sys;sys.path.insert(0,'%s');from bench import kenv;print(bool(kenv.secret('HF_TOKEN')))\"" % SRC,
}.items():
  probe[k] = kenv.sh(c, quiet=True)[1].strip()[-1200:]
report["machine"] = probe
save()
clock.mark("probe", t)

# ------------------------------------------------------------------ 2. dataset structure
t = time.time()
try:
  root = kenv.download_dataset()
  tasks = sorted(p.parent for p in root.glob("tasks/*/task.toml"))
  summ = {"n_tasks": len(tasks), "top_level": sorted(os.listdir(root)), "tasks": {}}
  for d in tasks:
    info: dict = {}
    try:
      tt = tomllib.loads((d / "task.toml").read_text())
      # keep structural tables only
      info["toml_tables"] = {k: (v if k != "metadata" else
                                 {mk: mv for mk, mv in v.items() if not isinstance(mv, str) or len(mv) < 200})
                             for k, v in tt.items()}
    except Exception as e:  # noqa: BLE001
      info["toml_error"] = str(e)
    info["top_files"] = sorted(os.listdir(d))
    ins = d / "instruction.md"
    info["instruction_chars"] = len(ins.read_text()) if ins.exists() else None
    env = d / "environment"
    if env.exists():
      files = [p for p in env.rglob("*") if p.is_file()]
      info["env_n_files"] = len(files)
      info["env_bytes"] = sum(p.stat().st_size for p in files)
      info["env_ext"] = {}
      for p in files:
        info["env_ext"][p.suffix.lower()] = info["env_ext"].get(p.suffix.lower(), 0) + 1
      info["env_dirs_l2"] = sorted({"/".join(p.relative_to(env).parts[:2]) for p in files})[:40]
      df = env / "Dockerfile"
      if df.exists():
        steps = []
        for line in re.sub(r"\\\n", " ", df.read_text()).splitlines():
          s = line.strip()
          if s and not s.startswith("#"):
            steps.append(s[:400])
        info["dockerfile"] = steps[:60]
      for comp in list(env.glob("docker-compose*.y*ml")) + list(env.glob("compose*.y*ml")):
        info.setdefault("compose", {})[comp.name] = comp.read_text()[:3000]
    tests = d / "tests"
    if tests.exists():
      info["tests_files"] = sorted(str(p.relative_to(tests)) for p in tests.rglob("*") if p.is_file())[:60]
      ts = tests / "test.sh"
      if ts.exists():  # how the grader is invoked (paths/env only, needed to emulate the verifier)
        info["test_sh_head"] = [l for l in ts.read_text().splitlines() if l.strip()][:40]
    summ["tasks"][d.name] = info
  # shared dirs outside tasks/ (e.g. world images)
  summ["other_dirs"] = {p.name: sorted(os.listdir(p))[:50] for p in root.iterdir()
                        if p.is_dir() and p.name not in ("tasks", ".cache", ".git")}
  report["dataset"] = summ
  kenv.sh(f"du -sh {root}; du -sh {root}/* | sort -h | tail -5")
except Exception as e:  # noqa: BLE001
  report["dataset_error"] = repr(e)
save()
clock.mark("dataset", t)

# ------------------------------------------------------------------ 3. models
TOOLS = [{"type": "function", "function": {
    "name": "run_shell", "description": "Run a bash command and return its output.",
    "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
                   "required": ["command"]}}}]
CANDIDATES = {"gemma": ["gemma4:26b"], "gptoss": ["gpt-oss:20b"]}
report["models"] = {}
t = time.time()
kenv.ollama_install(ctx=32768, parallel=2)
clock.mark("ollama_install", t)
working = {}
for fam, tags in CANDIDATES.items():
  for tag in tags:
    t = time.time()
    r: dict = {"pulled": kenv.ollama_pull(tag)}
    clock.mark(f"pull_{tag}", t)
    if not r["pulled"]:
      report["models"][tag] = r
      continue
    t = time.time()
    try:
      a = kenv.chat(tag, [{"role": "user", "content": "Use run_shell to list the files in /tmp."}],
                    tools=TOOLS, max_tokens=1024)
      msg = a["choices"][0]["message"]
      r["tool_call_ok"] = bool(msg.get("tool_calls"))
      r["tool_call"] = json.dumps(msg.get("tool_calls"))[:300]
      r["first_call_sec"] = a["_sec"]
      b = kenv.chat(tag, [{"role": "user", "content":
                           "A 6 m simply supported beam carries 12 kN/m. Give max moment in kNm, "
                           "showing the formula. Be brief."}], max_tokens=1500)
      u = b.get("usage", {})
      r["gen_sec"] = b["_sec"]
      r["usage"] = u
      r["tok_per_sec"] = round((u.get("completion_tokens") or 0) / max(b["_sec"], 0.01), 1)
      r["answer_tail"] = (b["choices"][0]["message"].get("content") or "")[-200:]
      r["gpu_mem"] = kenv.sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader", quiet=True)[1]
      r["ollama_ps"] = kenv.sh("ollama ps", quiet=True)[1]
      working[fam] = tag
    except Exception as e:  # noqa: BLE001
      r["error"] = repr(e)[:500]
    clock.mark(f"test_{tag}", t)
    report["models"][tag] = r
    save()
    kenv.ollama_unload_all()
    if fam in working:
      break

# ------------------------------------------------------------------ 4. smoke via minieval
SMOKE = ("Create the file /app/smoke/hello.txt containing exactly the text 'hello' and then "
         "finish with a one-line summary.")


async def smoke(harness: str, tag: str) -> dict:
  src = SRC / "baselines" / harness
  py = kenv.harness_venv(src)
  port = 18000 + abs(hash((harness, tag))) % 1000
  log = OUT / f"smoke_{harness}_{tag.replace(':', '_')}.serve.log"
  env = {"REASONING_EFFORT": "high", "MAX_OUTPUT_TOKENS": "8000", "COMPACT_AT_TOKENS": "24000"}
  proc = minieval.start_harness(f"{py} {{src}}/serve.py", src, port,
                                kenv.model_env(tag, f"openai-compatible/{tag}"), env, log)
  try:
    if not await minieval.wait_port(port, 120):
      return {"status": "no_listen", "log_tail": log.read_text()[-1500:]}
    kenv.sh("rm -rf /app/smoke", quiet=True)
    spec = minieval.TaskSpec(task_id="smoke", instruction=SMOKE, workdir="/app", timeout_sec=900)
    res = await minieval.Evaluator(spec, OUT / f"smoke_{harness}_{tag.replace(':', '_')}.jsonl").run(
        f"ws://127.0.0.1:{port}")
    out = dict(res.__dict__)
    p = Path("/app/smoke/hello.txt")
    out["file_ok"] = p.exists() and p.read_text().strip() == "hello"
    out["serve_log_tail"] = log.read_text()[-800:]
    return out
  finally:
    minieval.stop(proc)


report["smoke"] = {}
for fam, tag in working.items():
  for harness in ("custom-openai", "plan-verify"):
    t = time.time()
    try:
      report["smoke"][f"{harness}|{tag}"] = asyncio.run(smoke(harness, tag))
    except Exception as e:  # noqa: BLE001
      report["smoke"][f"{harness}|{tag}"] = {"error": repr(e)[:800]}
    clock.mark(f"smoke_{harness}_{tag}", t)
    save()
  kenv.ollama_unload_all()

save()
print("RECON DONE", json.dumps({k: (v if k != "dataset" else "...") for k, v in report.items()},
                                default=str)[:3000])
