"""Prints a numbers-only summary of an eval/run.py results.json (safe for public logs):
task id, score, status, seconds, tokens. No free text from tasks or the harness."""
import json, sys

NUM = (int, float)


def pick(d: dict) -> dict:
  out = {}
  for k, v in d.items():
    lk = k.lower()
    if isinstance(v, bool) or v is None:
      continue
    if isinstance(v, NUM) and any(w in lk for w in ("score", "reward", "token", "sec", "time", "cost", "attempt")):
      out[k] = v
    elif isinstance(v, str) and lk in ("status", "task", "task_id", "id", "name", "outcome") and len(v) < 80:
      out[k] = v
    elif isinstance(v, dict) and lk in ("usage", "tokens", "timing"):
      out[k] = {kk: vv for kk, vv in v.items() if isinstance(vv, NUM) and not isinstance(vv, bool)}
  return out


def main(path: str) -> None:
  try:
    r = json.load(open(path))
  except Exception as e:  # noqa: BLE001
    print(json.dumps({"error": f"no results.json: {type(e).__name__}"}))
    return
  tasks = r.get("tasks") or {}
  items = tasks.items() if isinstance(tasks, dict) else ((t.get("task") or t.get("id"), t) for t in tasks)
  summary = {"overall": pick(r), "tasks": {str(k): pick(v) for k, v in items if isinstance(v, dict)}}
  print(json.dumps(summary, indent=1))


if __name__ == "__main__":
  main(sys.argv[1])
