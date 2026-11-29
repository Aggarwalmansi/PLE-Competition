"""R005 night batch: our harness vs the R003 baselines, run sequentially (no proot).
R004 was invalid: inside proot slots the agent could list /filesystem but not open anything
inside it, so every trial ran blind. Baselines stay from R003 (sequential, valid):
base|gemma 0.001, base|gptoss 0.020, same runner and 20 min/task budget.
  full = all components; gc = gate + controller only. 32 trials, about 9 h."""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("AGENT_SEC", "1200")
os.environ.setdefault("AGENT_STOP_H", "9.75")
os.environ.setdefault("GUARD_H", "10.5")
os.environ.setdefault("SLOTS", "1")
from bench import batch  # noqa: E402

GC = {"PLE_GATE": "1", "PLE_CTRL": "1"}
FULL = {**GC, "PLE_DOCS": "1", "PLE_CALC": "1", "PLE_CHECKLIST": "1", "PLE_VERIFY": "1"}
batch.RUN = "R005"
batch.CONFIGS = [
    ("gemma", "full", ".", FULL), ("gptoss", "full", ".", FULL),
    ("gemma", "gc", ".", GC), ("gptoss", "gc", ".", GC),
]
batch.run_main()
