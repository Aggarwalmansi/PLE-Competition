"""R006: is the ~0 floor a time-budget effect? Gemma 4, baseline vs our full harness, on the 4
checks/judge tasks where the full harness produced files in R005, with 60 min per task (3x R005).
8 trials, about 8-9 h, sequential."""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("AGENT_SEC", "3600")
os.environ.setdefault("AGENT_STOP_H", "9.25")
os.environ.setdefault("GUARD_H", "10.5")
os.environ.setdefault("SLOTS", "1")
from bench import batch  # noqa: E402

FULL = {k: "1" for k in ("PLE_GATE", "PLE_CTRL", "PLE_DOCS", "PLE_CALC", "PLE_CHECKLIST", "PLE_VERIFY")}
PICK = ["wind-diaphragm-shear", "roof-deck-design", "mv-conveyance-study", "lv-cable-sizing"]
batch.TASKS = {t: batch.TASKS[t] for t in PICK}
batch.RUN = "R006"
batch.CONFIGS = [("gemma", "full", ".", FULL), ("gemma", "base", "baselines/custom-openai", {})]
batch.run_main()
