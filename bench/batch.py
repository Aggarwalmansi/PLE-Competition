"""Generic batch runner (used by jobs/R003+): variants x model families x dev tasks.
Configure by setting batch.CONFIGS / batch.TASKS / batch.RUN before calling batch.main().

- Time guard: no new agent trial after AGENT_STOP_H; judge grading stops at GUARD_H.
- Every finished trial is appended to /kaggle/working/out/results.jsonl and
  summary.json is rewritten, so a cut-off run still leaves usable results.
- checks tasks are graded right away; judge tasks (rubric, checks-judge) are graded
  at the end by one neutral local judge (deliverable snapshots kept in /kaggle/tmp).
- DRY_RUN=1 runs the whole control flow with stubs in about a minute (no GPU, no data).
"""

import asyncio
import json
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import kenv, minieval  # noqa: E402

DRY = os.environ.get("DRY_RUN") == "1"
T0 = time.time()
AGENT_STOP_H = float(os.environ.get("AGENT_STOP_H", "9.5"))
GUARD_H = float(os.environ.get("GUARD_H", "10.5"))
AGENT_SEC = int(os.environ.get("AGENT_SEC", "1500"))       # dev budget per task (official: 6 h)
SRC = Path(__file__).resolve().parents[1]
OUT = kenv.OUT
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "logs").mkdir(exist_ok=True)
SNAP = kenv.TMP / "snapshots"

# 8 representative non-world tasks: 4 disciplines x {checks, checks-judge, rubric}
TASKS = {
    "wind-diaphragm-shear": "checks", "roof-deck-design": "checks",
    "mv-conveyance-study": "checks", "heat-rejection-life-cycle-cost": "checks",
    "data-center-site-model": "checks", "lv-cable-sizing": "checks-judge",
    "foundation-strategy": "checks-judge", "fire-test-validation-memo": "rubric",
}
DELIV = {}  # filled from dev_set.yaml content below (paths only)
MODELS = {"gemma": ("gemma4:26b", "google-cloud/gemma-4-26b"),
          "gptoss": ("gpt-oss:20b", "google-cloud/gpt-oss-120b")}
# priority order: if time runs out, the most informative configs are done first
# each config: (family, variant_name, harness folder relative to SRC, extra env)
CONFIGS = [("gemma", "base", "baselines/custom-openai", {})]
RUN = "batch"
JUDGES = ["qwen3:30b", "gpt-oss:20b"]
HARNESS_ENV = {"REASONING_EFFORT": "high", "MAX_OUTPUT_TOKENS": "8000", "COMPACT_AT_TOKENS": "24000"}

state = {"run": None, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "trials": [], "notes": []}


def hours() -> float:
  return (time.time() - T0) / 3600


def record(rec: dict) -> None:
  rec["elapsed_h"] = round(hours(), 3)
  with (OUT / "results.jsonl").open("a") as f:
    f.write(json.dumps(rec, default=str) + "\n")
  state["trials"].append({k: rec.get(k) for k in
                          ("config", "task", "grading", "status", "score", "wall_sec",
                           "input_tokens", "output_tokens", "model_calls", "n_exec", "phase")})
  write_summary()


def write_summary() -> None:
  state["elapsed_h"] = round(hours(), 3)
  by: dict = {}
  for t in state["trials"]:
    if t.get("score") is not None:
      by.setdefault(t["config"], []).append(t["score"])
  state["mean_by_config"] = {k: round(sum(v) / len(v), 4) for k, v in by.items()}
  (OUT / "summary.json").write_text(json.dumps(state, indent=1, default=str))


# ------------------------------------------------------------------ stubs for DRY_RUN
if DRY:
  class _FakeEnv:
    def __init__(self, d, log):
      self.instruction, self.workdir, self.reward_scale, self.has_compose = "dry", "/tmp", 1.0, False
    def setup(self): return {"run_ok": 1}
    def write_final(self, *a): pass
    def snapshot(self, *a): pass
    def restore(self, *a): pass
    def grade(self, judge_env, timeout=0): return {"score": 0.5, "test_exit": 0}

  class _FakeEval:
    def __init__(self, spec, transcript=None): self.spec = spec
    async def run(self, url):
      return minieval.TrialResult(task_id=self.spec.task_id, status="done", wall_sec=0.1)

  TaskEnvCls = _FakeEnv
  EvalCls = _FakeEval
else:
  from bench.tasks import TaskEnv as TaskEnvCls  # noqa: E402
  EvalCls = minieval.Evaluator


def load_model(tag: str) -> bool:
  if DRY:
    return True
  note = kenv.ensure_ollama()
  if note:
    state["notes"].append(f"before loading {tag}: {note}")
  kenv.ollama_unload_all()
  if not kenv.ollama_pull(tag):
    return False
  try:  # warm-up (first load can take minutes)
    kenv.chat(tag, [{"role": "user", "content": "Say OK."}], max_tokens=200, timeout=1200)
    return True
  except Exception as e:  # noqa: BLE001
    state["notes"].append(f"warmup {tag}: {e!r}"[:300])
    return False


async def trial(task: str, grading: str, fam: str, variant: str, hdir: str, venv: dict,
                root: Path, slot=None) -> dict:
  tag, api = MODELS[fam]
  harness = variant
  cfg = f"{variant}|{fam}"
  tid = f"{cfg}|{task}".replace("|", "__").replace(":", "_")
  rec = {"config": cfg, "task": task, "grading": grading, "model": tag, "harness": harness,
         "phase": "agent"}
  env = (TaskEnvCls(root / "tasks" / task, OUT / "logs" / f"{tid}.env.log", slot) if slot is not None
         else TaskEnvCls(root / "tasks" / task, OUT / "logs" / f"{tid}.env.log"))
  if env.has_compose:
    rec.update(status="skipped_compose")
    return rec
  t = time.time()
  rec["setup"] = await asyncio.to_thread(env.setup)
  rec["setup_sec"] = round(time.time() - t, 1)
  if not DRY:  # R004 ran blind for a night: confirm the agent's view can open nested input files
    rec["inputs_visible"] = await asyncio.to_thread(inputs_visible, env)
  src = (SRC / hdir).resolve()
  py = kenv.harness_venv(src) if not DRY else Path(sys.executable)
  if not DRY:  # setup may run apt/pip as root; make sure the model server survived
    async with OLLAMA_LOCK:
      note = await asyncio.to_thread(kenv.ensure_ollama, tag)
    if note:
      rec["ollama_restart"] = note
      state["notes"].append(f"{task}: {note}")
  port = 18100 + (slot.sid if slot is not None and slot.sid is not None else 0) * 7 + len(state["trials"]) % 400
  proc = None
  if not DRY:
    proc = minieval.start_harness(f"{py} {{src}}/serve.py", src, port, kenv.model_env(tag, api),
                                  {**HARNESS_ENV, **venv}, OUT / "logs" / f"{tid}.serve.log")
  try:
    if not DRY and not await minieval.wait_port(port, 120):
      rec["status"] = "no_listen"
      return rec
    spec = minieval.TaskSpec(task_id=task, instruction=env.instruction, workdir=env.workdir,
                             timeout_sec=AGENT_SEC, env=getattr(env, "env", {}),
                             wrap=(slot.argv if slot is not None and slot.isolated else None))
    res = await EvalCls(spec, OUT / "logs" / f"{tid}.jsonl").run(f"ws://127.0.0.1:{port}")
    rec.update({k: v for k, v in res.__dict__.items() if k != "logs_tail"})
    rec["final_message"] = (res.final_message or "")[:3000]
  finally:
    if proc:
      minieval.stop(proc)
  env.write_final(rec.get("final_message", ""), harness)
  if grading == "checks":
    try:
      rec.update(await asyncio.to_thread(env.grade, {}))
    except Exception as e:  # noqa: BLE001
      rec["grade_error"] = repr(e)[:500]
  else:
    snap = SNAP / f"{tid}.tgz"
    await asyncio.to_thread(env.snapshot, DELIV.get(task, ["/app/", "/filesystem/"]), snap)
    rec["snapshot"] = str(snap)
    rec["score"] = None
    rec["pending_judge"] = True
  return rec


SLOTS = int(os.environ.get("SLOTS", "1"))
OLLAMA_LOCK: asyncio.Lock  # created per event loop in run_pool


def make_slots() -> list:
  """SLOTS>1 uses proot isolation, only if the self-test passes (else sequential)."""
  from bench.slots import Slot
  if SLOTS <= 1 or DRY:
    return [None] * max(1, SLOTS if DRY else 1)
  kenv.sh("command -v proot >/dev/null || (apt-get -qq update >/dev/null 2>&1; "
          "apt-get -qq install -y proot >/dev/null 2>&1); proot --version | head -2", quiet=False)
  ok = selftest_slots()
  state["slot_selftest"] = ok
  if not ok:
    state["notes"].append("slot self-test failed: running sequentially")
    return [None]
  slots = [Slot(i, kenv.TMP / "slots") for i in range(SLOTS)]
  if not nested_probe(slots[0]):
    state["slot_selftest"] = False
    state["notes"].append("slot nested-path probe failed: running sequentially")
    return [None]
  return slots


def nested_probe(slot) -> bool:
  """R004: proot listed /filesystem but could not open entries inside it, so every agent ran
  blind while the shallow self-test passed. Probe deep paths the way the agent touches them."""
  import subprocess
  slot.reset()
  deep = slot.host("/filesystem/probe_dir/sub dir/inner")
  os.makedirs(deep, exist_ok=True)
  Path(deep, "f.txt").write_text("deep-ok")
  cmd = ("ls -R /filesystem/probe_dir >/dev/null && cat '/filesystem/probe_dir/sub dir/inner/f.txt' && "
         "cd /filesystem/probe_dir && test -d 'sub dir' && python3 -c \"print(open('sub dir/inner/f.txt').read())\"")
  try:
    p = subprocess.run(slot.argv(cmd, "/filesystem"), capture_output=True, text=True, timeout=60)
    ok = p.returncode == 0 and p.stdout.count("deep-ok") == 2
    state["slot_probe"] = (p.stdout + p.stderr)[-300:]
  except Exception as e:  # noqa: BLE001
    ok, state["slot_probe"] = False, repr(e)[:300]
  slot.reset()
  return ok


def inputs_visible(env) -> bool | None:
  """True if a file under the workdir can be read through the agent's exec path;
  None if the workdir has no files at all (nothing to check)."""
  import subprocess
  host = env.H(env.workdir)
  files = [os.path.join(r, f) for r, _, fs in os.walk(host) for f in fs][:1]
  if not files:
    return None
  rel = env.workdir.rstrip("/") + files[0][len(host.rstrip("/")):]
  argv = env.slot.argv(f"head -c 1 {shlex_quote(rel)} >/dev/null", env.workdir)
  try:
    return subprocess.run(argv, capture_output=True, timeout=60).returncode == 0
  except Exception:  # noqa: BLE001
    return False


def shlex_quote(s: str) -> str:
  return "'" + s.replace("'", "'\\''") + "'"


def preflight(configs: list) -> list:
  """R003: a missing module made our harness fail to start and 32 trials were wasted.
  Start every config's harness once (no model needed to listen); drop the ones that fail."""
  if DRY:
    return configs
  keep = []
  for fam, variant, hdir, venv in configs:
    src = (SRC / hdir).resolve()
    log = OUT / "logs" / f"preflight__{variant}__{fam}.serve.log"
    try:
      py = kenv.harness_venv(src)
      proc = minieval.start_harness(f"{py} {{src}}/serve.py", src, 18990, kenv.model_env(*MODELS[fam]),
                                    {**HARNESS_ENV, **venv}, log)
      ok = asyncio.run(minieval.wait_port(18990, 90))
      minieval.stop(proc)
    except Exception as e:  # noqa: BLE001
      ok = False
      state["notes"].append(f"preflight {variant}|{fam}: {e!r}"[:300])
    state.setdefault("preflight", {})[f"{variant}|{fam}"] = ok
    if ok:
      keep.append((fam, variant, hdir, venv))
    else:
      tail = log.read_text()[-600:] if log.exists() else ""
      state["notes"].append(f"preflight FAILED {variant}|{fam}: {tail}")
      print(f"PREFLIGHT FAILED {variant}|{fam}\n{tail}", flush=True)
  write_summary()
  return keep


def selftest_slots() -> bool:
  try:
    import runpy
    g = runpy.run_path(str(SRC / "scripts" / "selftest_slots.py"), run_name="selftest")
    return bool(g["run"](kenv.TMP / "selftest", OUT / "logs"))
  except Exception as e:  # noqa: BLE001
    state["notes"].append(f"selftest error: {e!r}"[:400])
    return False


async def run_pool(jobs: list, slots: list, root: Path, pending: list) -> None:
  global OLLAMA_LOCK
  OLLAMA_LOCK = asyncio.Lock()
  queue = list(jobs)

  async def worker(slot):
    while queue:
      if hours() > AGENT_STOP_H:
        state["notes"].append(f"time guard: stopped agent trials at {hours():.2f} h")
        return
      (fam, variant, hdir, venv), task, grading = queue.pop(0)
      try:
        rec = await trial(task, grading, fam, variant, hdir, venv, root, slot)
      except Exception:  # noqa: BLE001
        rec = {"config": f"{variant}|{fam}", "task": task, "grading": grading,
               "status": "runner_error", "error": traceback.format_exc()[-1500:]}
      if rec.get("pending_judge"):
        rec["slot_root"] = str(slot.root) if slot is not None and slot.isolated else None
        pending.append(rec)
      record(rec)
      print(f"[{hours():.2f}h] slot={getattr(slot, 'sid', None)} {rec.get('config')} {task}: "
            f"{rec.get('status')} score={rec.get('score')}", flush=True)

  await asyncio.gather(*(worker(s) for s in slots))


def main() -> None:
  state["run"] = RUN
  # ---------------------------------------------------------------- data
  if DRY:
    root = kenv.TMP / "dry"
  else:
    tok = kenv.secret("HF_TOKEN")
    if not tok:
      try:
        from kaggle_secrets import UserSecretsClient  # type: ignore
        UserSecretsClient().get_secret("HF_TOKEN")
      except Exception as e:  # noqa: BLE001
        state["notes"].append(f"HF_TOKEN unavailable: {type(e).__name__}")
      state["fatal"] = "HF_TOKEN secret not available: attach it in the notebook's Add-ons > Secrets"
      write_summary()
      print(state["fatal"])
      return
    t = time.time()
    allow = [f"tasks/{t}/**" for t in TASKS] + [
        "tasks/*/task.toml", "tasks/*/environment/Dockerfile", "tasks/*/environment/*compose*",
        "tasks/*/tests/test.sh", "*.md", "*.yaml", "*.json"]
    root = kenv.download_dataset(allow=None if os.environ.get("FULL_DOWNLOAD") == "1" else allow)
    state["download_sec"] = round(time.time() - t, 1)
    kenv.sh(f"du -sh {root} {root}/* | tail -8")
    # structural summary of all tasks for RECON (no instructions/rubrics/answers)
    sys.argv = ["x"]
    try:
      import runpy
      runpy.run_path(str(SRC / "scripts" / "dataset_structure.py"),
                     init_globals={"ROOT": root, "OUT": OUT}, run_name="__main__")
    except Exception as e:  # noqa: BLE001
      state["notes"].append(f"structure summary failed: {e!r}"[:300])
    try:
      import yaml  # type: ignore
      ds = yaml.safe_load((SRC / "scripts" / "dev_deliverables.yaml").read_text())
      DELIV.update(ds)
    except Exception as e:  # noqa: BLE001
      state["notes"].append(f"deliverables: {e!r}"[:200])
    kenv.ollama_install(ctx=32768, parallel=2)
  write_summary()

  global CONFIGS
  CONFIGS = preflight(CONFIGS)
  pending: list[dict] = []
  slots = make_slots()
  state["slots"] = [getattr(sl, "sid", None) for sl in slots]
  phases: list[tuple[str, list]] = []  # consecutive configs of one family share a model load
  for c in CONFIGS:
    if phases and phases[-1][0] == c[0]:
      phases[-1][1].append(c)
    else:
      phases.append((c[0], [c]))
  loaded = None
  for fam, cfgs in phases:
    if hours() > AGENT_STOP_H:
      break
    tag = MODELS[fam][0]
    if loaded != tag:
      t = time.time()
      if not load_model(tag):
        state["notes"].append(f"model {tag} failed to load")
        continue
      loaded = tag
      state.setdefault("load_sec", {})[tag] = round(time.time() - t, 1)
    if not DRY:
      for _, _, hdir, _ in cfgs:
        kenv.harness_venv((SRC / hdir).resolve())
    jobs = [(c, task, grading) for c in cfgs for task, grading in TASKS.items()]
    asyncio.run(run_pool(jobs, slots, root, pending))

  # ---------------------------------------------------------------- judge pass
  judge = None
  if pending and hours() < GUARD_H:
    for j in JUDGES:
      if load_model(j):
        judge = j
        break
  state["judge_model"] = judge
  jenv = {"JUDGE_BASE_URL": kenv.OLLAMA + "/v1", "JUDGE_API_KEY": "local", "JUDGE_MODEL": judge or ""}
  for rec in pending:
    if judge is None or hours() > GUARD_H:
      state["notes"].append(f"judge pass stopped at {hours():.2f} h; {rec['task']} ungraded")
      continue
    tid = Path(rec["snapshot"]).stem
    env = TaskEnvCls(root / "tasks" / rec["task"], OUT / "logs" / f"{tid}.grade.log")
    try:
      env.setup()
      env.restore(Path(rec["snapshot"]))
      env.write_final(rec.get("final_message", ""), rec["harness"])
      g = env.grade(jenv)
    except Exception as e:  # noqa: BLE001
      g = {"grade_error": repr(e)[:500]}
    out = {**{k: rec[k] for k in ("config", "task", "grading", "model", "harness")}, **g,
           "phase": "judge", "judge_model": judge, "status": rec.get("status"),
           "wall_sec": rec.get("wall_sec"), "input_tokens": rec.get("input_tokens"),
           "output_tokens": rec.get("output_tokens"), "model_calls": rec.get("model_calls"),
           "n_exec": rec.get("n_exec")}
    record(out)
    print(f"[{hours():.2f}h] judge {out['config']} {out['task']}: score={out.get('score')}", flush=True)
  state["finished"] = True
  write_summary()


def run_main() -> None:
  try:
    main()
  except Exception:  # noqa: BLE001
    state["fatal"] = traceback.format_exc()[-3000:]
    write_summary()
    raise
  print(f"{RUN} DONE", json.dumps(state.get("mean_by_config")), f"{hours():.2f} h")
