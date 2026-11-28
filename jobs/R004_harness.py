"""R004 night batch: our harness on both families (R003 lost these configs: doctools.py was not
packed). Baselines come from R003 (base|gemma 0.001, base|gptoss 0.020, same runner and budget).
  full = all components (H1 gate, H5 controller, H2 calc, H6 doc tools, H4 checklist, H3 verifier)
  gc   = gate + controller only (ablation)
  base repeats run last, for run-to-run variance (dropped first by the time guard)."""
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
batch.RUN = "R004"
batch.CONFIGS = [
    ("gemma", "full", ".", FULL), ("gemma", "gc", ".", GC),
    ("gptoss", "full", ".", FULL), ("gptoss", "gc", ".", GC),
    ("gemma", "base2", "baselines/custom-openai", BASE), ("gptoss", "base2", "baselines/custom-openai", BASE),
]
batch.run_main()
