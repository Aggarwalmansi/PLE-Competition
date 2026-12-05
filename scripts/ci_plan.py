"""Reads eval-request.yaml (+ workflow_dispatch overrides) and prints GitHub step outputs.
Refuses eval mode unless the repo variable EVAL_ALLOWED is "true" (owner's go-ahead)."""
import json, os, sys
import yaml

# dev tasks that need no world image (no compose/MCP); ids are public in eval/dev_set.yaml
NONWORLD17 = [
    "cooling-water-flush-plan", "data-center-site-model", "data-hall-device-takeoff",
    "data-hall-mep-routing", "data-hall-mep-routing-offset", "division-26-specifications",
    "eor-review-corrections", "fire-test-validation-memo", "foundation-strategy",
    "frame-extension-method", "heat-rejection-life-cycle-cost", "landscape-sheet-revision",
    "lv-cable-sizing", "mv-conveyance-study", "roof-deck-design", "seismic-diaphragm-shear",
    "wind-diaphragm-shear"]
DEFAULTS = {"mode": "smoke", "label": "run", "entry_dir": ".", "model": "gemini-3.8-flash",
            "judge_model": "gemini-3.8-flash", "tasks": "nonworld17", "max_parallel": 2,
            "time_cap_sec": 3600, "min_call_interval_sec": 0, "harness_env": {}}


def main(path: str) -> None:
  req = {**DEFAULTS, **(yaml.safe_load(open(path)) or {})}
  for k in ("mode", "tasks", "label"):
    if os.environ.get(f"IN_{k.upper()}"):
      req[k] = os.environ[f"IN_{k.upper()}"]
  mode = str(req["mode"]).strip()
  if mode not in ("smoke", "check", "eval"):
    sys.exit(f"mode must be smoke, check or eval, got {mode!r}")
  if mode == "eval" and os.environ.get("EVAL_ALLOWED", "").lower() != "true":
    sys.exit("eval mode is blocked: set the repo variable EVAL_ALLOWED=true "
             "(gh variable set EVAL_ALLOWED --body true) once free-tier data use is confirmed")
  tasks = req["tasks"]
  if isinstance(tasks, str):
    tasks = NONWORLD17 if tasks.strip() == "nonworld17" else [t.strip() for t in tasks.split(",") if t.strip()]
  if mode in ("smoke", "check"):
    tasks = [mode]
  bad = [t for t in tasks if not t.replace("-", "").isalnum()]
  if bad:
    sys.exit(f"bad task ids: {bad}")
  cfg = {k: req[k] for k in ("entry_dir", "model", "judge_model", "time_cap_sec",
                             "min_call_interval_sec", "harness_env")}
  print(f"mode={mode}")
  print(f"label={str(req['label'])[:60]}")
  print(f"tasks={json.dumps(tasks)}")
  print(f"max_parallel={int(req['max_parallel'])}")
  print(f"cfg={json.dumps(cfg)}")
  print(f"plan: {mode} {req['label']} {len(tasks)} task(s) model={req['model']}", file=sys.stderr)


if __name__ == "__main__":
  main(sys.argv[1])
