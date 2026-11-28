"""R003 night batch: baseline vs our harness, both model families (8 dev tasks, 20 min/task).
R002a gave only custom-openai|gemma (runner bugs killed the rest), so the baseline is rerun here
on both families under the same fixed runner.
  base = baselines/custom-openai (unmodified sample)
  full = our harness, all components (H1 gate, H5 controller, H2 calc, H6 doc tools,
         H4 checklist, H3 verifier)
  gc   = gate + controller only (ablation; runs last, dropped first by the time guard)
Order puts the base/full pair of each family first so the core comparison finishes."""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("AGENT_SEC", "1200")
os.environ.setdefault("AGENT_STOP_H", "9.75")
os.environ.setdefault("GUARD_H", "10.5")
os.environ.setdefault("SLOTS", "2")
from bench import batch  # noqa: E402

BASE = {}
GC = {"PLE_GATE": "1", "PLE_CTRL": "1"}
FULL = {**GC, "PLE_DOCS": "1", "PLE_CALC": "1", "PLE_CHECKLIST": "1", "PLE_VERIFY": "1"}
batch.RUN = "R003"
batch.CONFIGS = [
    ("gemma", "base", "baselines/custom-openai", BASE), ("gemma", "full", ".", FULL),
    ("gptoss", "base", "baselines/custom-openai", BASE), ("gptoss", "full", ".", FULL),
    ("gemma", "gc", ".", GC), ("gptoss", "gc", ".", GC),
]
batch.run_main()
