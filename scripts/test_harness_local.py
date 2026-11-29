"""Local plumbing test: harness serve.py <-> minieval <-> scripted mock endpoint.
No model, no dataset. Usage: python scripts/test_harness_local.py <scratch_dir>"""

import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
work = Path(sys.argv[1]).resolve()
target = work / "app" / "output" / "report.md"
T = str(target)
os.environ.setdefault("MOCK_SCRIPT", json.dumps([
    {"tool": "bash", "args": {"command": "ls"}},
    {"text": "All done, report written."},                       # premature finish -> gate
    {"tool": "write_file", "args": {"path": str(target), "content": "# Report\nok\n"}},
    {"text": "Wrote the report."},
]))
sys.path.insert(0, str(ROOT / "scripts"))
import mock_llm  # noqa: E402
from bench import minieval  # noqa: E402


async def main():
  (work / "app").mkdir(parents=True, exist_ok=True)
  mock_llm.serve(18555)
  env = {"MODEL_NAME": "mock", "MODEL_API": "openai-compatible/mock",
         "MODEL_BASE_URL": "http://127.0.0.1:18555/v1", "OPENAI_BASE_URL": "http://127.0.0.1:18555/v1",
         "MODEL_API_KEY": "x", "OPENAI_API_KEY": "x"}
  flags = {k: os.environ.get(k, d) for k, d in (("PLE_GATE", "1"), ("PLE_CTRL", "1"), ("PLE_CHECKLIST", "0"),
                                                ("PLE_VERIFY", "0"), ("PLE_DOCS", "0"), ("PLE_CALC", "0"))}
  flags["REASONING_EFFORT"] = "high"
  log = work / "serve.log"
  proc = minieval.start_harness(f"{sys.executable} {{src}}/serve.py", ROOT, 18556, env, flags, log)
  try:
    assert await minieval.wait_port(18556, 30), log.read_text()[-2000:]
    spec = minieval.TaskSpec(task_id="t", workdir=str(work / "app"), timeout_sec=int(os.environ.get("TEST_TIMEOUT", "900")),
                             instruction=f"Write the findings to {target} as markdown.")
    res = await minieval.Evaluator(spec, work / "t.jsonl").run("ws://127.0.0.1:18556")
  finally:
    minieval.stop(proc)
  print("status", res.status, "| file exists", target.exists(), "| model calls", mock_llm.STATE["i"])
  for e in mock_llm.STATE["log"]:
    print(" call", e["call"], e["last_role"], "|", e["last"][:160].replace("\n", " "))
  print("final:", res.final_message[:100])


asyncio.run(main())
