"""R003 night batch: harness components vs baseline, both model families.
Variants (all on the same 8 tasks, 20 min/task, same local judge):
  gc   = our harness with H1 deliverable gate + H5 controller
  full = gc + H2 calc tool + H6 document tools
Baseline numbers come from R002a (custom-openai, same budget)."""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("AGENT_SEC", "1200")
os.environ.setdefault("AGENT_STOP_H", "9.75")
os.environ.setdefault("GUARD_H", "10.5")
from bench import batch  # noqa: E402

GC = {"PLE_GATE": "1", "PLE_CTRL": "1"}
FULL = {**GC, "PLE_DOCS": "1", "PLE_CALC": "1"}
batch.RUN = "R003"
batch.CONFIGS = [
    ("gemma", "full", ".", FULL), ("gptoss", "full", ".", FULL),
    ("gemma", "gc", ".", GC), ("gptoss", "gc", ".", GC),
]
batch.run_main()
