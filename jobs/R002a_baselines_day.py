"""R002a: R002 baselines with a 3.5 h guard (day run). Priority configs first:
custom-openai x {gemma, gpt-oss}, then plan-verify as far as time allows."""
import os, runpy
from pathlib import Path
os.environ.setdefault("AGENT_STOP_H", "3.0")
os.environ.setdefault("GUARD_H", "3.5")
os.environ.setdefault("AGENT_SEC", "1200")
runpy.run_path(str(Path(__file__).with_name("R002_baselines.py")), run_name="__main__")
