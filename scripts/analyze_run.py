"""Summarize a minieval run directory (results.jsonl + logs/*.jsonl) without reading raw logs.

Usage: python scripts/analyze_run.py kout/R002/out [--md]

Prints per-config scores and costs, and a heuristic failure classification per trial:
  F0 infra/crash, F1 missing deliverable, F2 timeout, F3 premature done,
  F4 loop/repetition, F5 tool-error heavy, F6 packaging/format (grader-reported),
  F7/F8 partial credit (needs grade detail), OK (score >= 0.8).
"""

import collections
import json
import re
import sys
from pathlib import Path


def load(out: Path):
  recs = [json.loads(l) for l in (out / "results.jsonl").read_text().splitlines() if l.strip()]
  final = {}
  for r in recs:  # judge-phase record supersedes the agent-phase one
    final[(r.get("config"), r.get("task"))] = {**final.get((r.get("config"), r.get("task")), {}), **r}
  return list(final.values())


def transcript_stats(out: Path, cfg: str, task: str) -> dict:
  tid = f"{cfg}|{task}".replace("|", "__").replace(":", "_")
  p = out / "logs" / f"{tid}.jsonl"
  st = {"cmds": 0, "repeat_max": 0, "nonzero": 0, "writes": [], "errors": 0}
  if not p.exists():
    return st
  seen = collections.Counter()
  for line in p.read_text(errors="replace").splitlines():
    try:
      e = json.loads(line)
    except json.JSONDecodeError:
      continue
    req, res = e.get("req") or {}, e.get("res") or {}
    if req.get("type") == "exec":
      st["cmds"] += 1
      seen[re.sub(r"\s+", " ", req.get("command", ""))[:200]] += 1
      if res.get("exit_code") not in (0, None):
        st["nonzero"] += 1
    elif req.get("type") == "write_file":
      st["writes"].append(req.get("path"))
    if res.get("ok") is False:
      st["errors"] += 1
  st["repeat_max"] = max(seen.values()) if seen else 0
  return st


def classify(r: dict, ts: dict) -> list[str]:
  s, status = r.get("score"), r.get("status")
  cls = []
  if status in ("runner_error", "no_listen", "crash", "no_connect", "protocol_violation") or r.get("grade_error"):
    cls.append("F0")
  if status == "timeout":
    cls.append("F2")
  if ts["repeat_max"] >= 4:
    cls.append("F4")
  if ts["cmds"] and ts["nonzero"] / max(ts["cmds"], 1) > 0.4:
    cls.append("F5")
  gj = (r.get("grade_json") or "").lower()
  if s is not None and s < 0.05:
    if any(k in gj for k in ("not found", "missing", "no such file", "zip")) or not ts["writes"]:
      cls.append("F1")
    if status == "done" and (r.get("model_calls") or 0) < 8:
      cls.append("F3")
  if s is not None and 0.05 <= s < 0.8:
    cls.append("F7/F8")
  if s is not None and s >= 0.8:
    cls.append("OK")
  if s is None:
    cls.append("UNGRADED")
  return cls or ["?"]


def main():
  out = Path(sys.argv[1])
  recs = load(out)
  by = collections.defaultdict(list)
  fails = collections.defaultdict(collections.Counter)
  rows = []
  for r in recs:
    ts = transcript_stats(out, r["config"], r["task"])
    c = classify(r, ts)
    by[r["config"]].append(r)
    for k in c:
      fails[r["config"]][k] += 1
    rows.append((r["config"], r["task"], r.get("grading"), r.get("status"), r.get("score"),
                 r.get("wall_sec"), r.get("input_tokens"), r.get("output_tokens"), ts["cmds"],
                 ts["repeat_max"], len(ts["writes"]), ",".join(c)))
  print("| config | task | grading | status | score | wall s | tok in | tok out | cmds | rep | writes | classes |")
  print("|" + "---|" * 12)
  for row in sorted(rows):
    print("| " + " | ".join("" if v is None else str(v) for v in row) + " |")
  print("\n| config | n | graded | mean score | mean wall s | tok in | tok out | failure classes |")
  print("|---|---|---|---|---|---|---|---|")
  for cfg, rs in sorted(by.items()):
    g = [r["score"] for r in rs if r.get("score") is not None]
    print(f"| {cfg} | {len(rs)} | {len(g)} | {sum(g)/len(g) if g else float('nan'):.3f} | "
          f"{sum((r.get('wall_sec') or 0) for r in rs)/len(rs):.0f} | "
          f"{sum((r.get('input_tokens') or 0) for r in rs)} | {sum((r.get('output_tokens') or 0) for r in rs)} | "
          f"{dict(fails[cfg])} |")
  s = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}
  print("\nnotes:", s.get("notes"), "| judge:", s.get("judge_model"), "| elapsed h:", s.get("elapsed_h"),
        "| fatal:", (s.get("fatal") or "")[:300])
  setup_fail = [(r["task"], (r.get("setup") or {}).get("run_fail"), len((r.get("setup") or {}).get("skipped", [])))
                for r in recs if (r.get("setup") or {}).get("run_fail") or (r.get("setup") or {}).get("skipped")]
  print("env replay issues (task, RUN failures, skipped lines):", sorted(set(setup_fail)))
  blind = [(r.get("config"), r["task"]) for r in recs if r.get("inputs_visible") is False]
  print("BLIND trials (agent could not open input files; scores invalid):", blind or "none")
  print("slots:", s.get("slots"), "| slot self-test:", s.get("slot_selftest"), "| preflight:", s.get("preflight"))
  print("grader issues:", [(r["task"], r.get("test_exit"), r.get("reward_parse_error"), r.get("grader_failed"))
                           for r in recs if r.get("score") is None or r.get("reward_parse_error")][:20])


if __name__ == "__main__":
  main()
