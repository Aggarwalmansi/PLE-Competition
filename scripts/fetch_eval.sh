#!/usr/bin/env bash
# Downloads one official-eval workflow run and decrypts it locally.
# Usage: scripts/fetch_eval.sh <run-id> [label]
# Key: ../.artifact_key (top folder, outside the git repo); same value as the ARTIFACT_KEY secret.
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=$1; LABEL=${2:-run-$1}
DEST=kout/$LABEL; mkdir -p "$DEST"
gh run download "$RUN" --repo Aggarwalmansi/PLE-Competition -D "$DEST/raw"
KEYF=../.artifact_key
for enc in "$DEST"/raw/*/run.tgz.enc; do
  [ -f "$enc" ] || continue
  t=$(basename "$(dirname "$enc")"); mkdir -p "$DEST/$t"
  openssl enc -d -aes-256-cbc -pbkdf2 -pass file:"$KEYF" -in "$enc" | tar xzf - -C "$DEST/$t"
done
python3 - "$DEST" <<'PY'
import json, sys, glob, os
rows = []
for f in sorted(glob.glob(os.path.join(sys.argv[1], "raw", "*", "summary.json"))):
  s = json.load(open(f))
  for t, v in (s.get("tasks") or {}).items():
    rows.append((t, v.get("score"), v.get("status")))
for r in rows: print(*r, sep=" | ")
sc = [r[1] for r in rows if isinstance(r[1], (int, float))]
print(f"tasks={len(rows)} mean={sum(sc)/len(sc):.3f}" if sc else "no scores")
PY
