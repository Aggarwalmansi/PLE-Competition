"""Self-test for proot slots (runs on Kaggle before enabling SLOTS>1). No model, no dataset:
two synthetic tasks run at once, each in its own slot, through the real harness + a mock
endpoint, and are graded by their own test.sh. Pass = both rewards 1 and real /app untouched."""

import asyncio
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def make_task(d: Path, k: int) -> None:
  (d / "environment").mkdir(parents=True, exist_ok=True)
  (d / "tests").mkdir(parents=True, exist_ok=True)
  (d / "task.toml").write_text('[metadata]\ngrading = "checks"\nreward_scale = 1\n')
  (d / "instruction.md").write_text("Write a short report to /app/output/report.md.\n")
  (d / "environment" / "input.txt").write_text(f"slot input {k}\n")
  (d / "environment" / "Dockerfile").write_text(
      "FROM python:3.12-slim\nWORKDIR /app\nCOPY input.txt /app/input.txt\n"
      f"RUN echo built-{k} > /app/built.txt\n")
  (d / "tests" / "test.sh").write_text(
      "#!/bin/bash\nmkdir -p /logs/verifier\n"
      f"if grep -q selftest /app/output/report.md && grep -q built-{k} /app/built.txt; then "
      "echo 1 > /logs/verifier/reward.txt; else echo 0 > /logs/verifier/reward.txt; fi\n")


def run(base: Path, logdir: Path) -> bool:
  import mock_llm  # noqa: WPS433
  from bench import minieval
  from bench.slots import Slot
  from bench.tasks import TaskEnv

  os.environ["MOCK_AUTO_TARGET"] = "/app/output/report.md"
  mock_llm.AUTO_TARGET = "/app/output/report.md"
  mock_llm.serve(18600)
  base.mkdir(parents=True, exist_ok=True)
  logdir.mkdir(parents=True, exist_ok=True)
  marker = Path("/app/.real_app_marker")
  real_app_existed = Path("/app").exists()
  model = {"MODEL_NAME": "mock", "MODEL_API": "openai-compatible/mock",
           "MODEL_BASE_URL": "http://127.0.0.1:18600/v1", "OPENAI_BASE_URL": "http://127.0.0.1:18600/v1",
           "MODEL_API_KEY": "x", "OPENAI_API_KEY": "x"}

  async def one(k: int) -> float | None:
    td = base / f"task{k}"
    make_task(td, k)
    slot = Slot(k, base / "slots")
    env = TaskEnv(td, logdir / f"selftest{k}.env.log", slot)
    await asyncio.to_thread(env.setup)
    port = 18610 + k
    proc = minieval.start_harness(f"{sys.executable} {{src}}/serve.py", ROOT, port, model,
                                  {"PLE_GATE": "1", "PLE_CTRL": "1"}, logdir / f"selftest{k}.serve.log")
    try:
      assert await minieval.wait_port(port, 60)
      spec = minieval.TaskSpec(task_id=f"selftest{k}", instruction=env.instruction, workdir=env.workdir,
                               timeout_sec=300, wrap=slot.argv)
      res = await minieval.Evaluator(spec, logdir / f"selftest{k}.jsonl").run(f"ws://127.0.0.1:{port}")
    finally:
      minieval.stop(proc)
    g = await asyncio.to_thread(env.grade, {})
    print(f"selftest slot {k}: status={res.status} grade={g}", flush=True)
    return g.get("score")

  async def both():
    return await asyncio.gather(one(0), one(1))

  scores = asyncio.run(both())
  untouched = (Path("/app").exists() == real_app_existed) and not Path("/app/output/report.md").exists() \
      if not real_app_existed else not Path("/app/output/report.md").exists()
  print("selftest scores", scores, "real /app untouched", untouched, flush=True)
  _ = marker
  return all(s == 1 for s in scores) and untouched


if __name__ == "__main__":
  print(run(Path(sys.argv[1]), Path(sys.argv[2])))
