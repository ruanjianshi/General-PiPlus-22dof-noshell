#!/usr/bin/env bash
# Watch a UFO training run and score every checkpoint with the posture gate.
#
# The trainer keeps all checkpoints, so the job here is to find the best one
# rather than to trust the last: FB-CPR-Aux losses fall monotonically while
# posture can get worse late in training (the 2026-12-24 run saturated at
# responsive=false with the actor pinned). Each checkpoint is evaluated on a
# fixed clip subset and its gate verdict plus tracking score are appended to
# a CSV, so the best passing checkpoint is recoverable from the log alone.
#
# Usage: monitor_ufo_run.sh <run-dir> [poll-seconds] [num-clips] [steps]
set -uo pipefail

RUN_DIR=${1:?usage: monitor_ufo_run.sh <run-dir> [poll] [clips] [steps]}
POLL=${2:-300}
NUM_CLIPS=${3:-12}
STEPS=${4:-200}

REPO=/home/sunteng/unilab-run
PY="$REPO/venv/bin/python"
OUT="$RUN_DIR/quality_scores.csv"

cd "$REPO" || exit 1
echo "iteration,passed,joint_pos_normalised,upright_fraction,foot_flat,head_upright,fell_fraction,reasons" > "$OUT"

seen=""
while true; do
  if ! pgrep -f "iterations=30000" > /dev/null 2>&1; then
    echo "[monitor] training process gone, final sweep"
    FINAL=1
  else
    FINAL=0
  fi

  for ckpt in "$RUN_DIR"/ckpt_*.pt "$RUN_DIR"/last.pt; do
    [ -f "$ckpt" ] || continue
    name=$(basename "$ckpt" .pt)
    case " $seen " in *" $name "*) continue ;; esac
    # Skip a checkpoint the trainer may still be writing.
    [ "$name" = "last" ] && [ $FINAL -eq 0 ] && continue
    if [ "$(find "$ckpt" -mmin -2 | wc -l)" -gt 0 ]; then continue; fi

    echo "[monitor] evaluating $name" >&2
    json="$RUN_DIR/eval_$name.json"
    if ! timeout 3600 "$PY" scripts/tools/eval_ufo_tracking.py \
        --ckpt "$ckpt" --num_clips "$NUM_CLIPS" --steps "$STEPS" \
        --output "$json" > "$RUN_DIR/eval_$name.log" 2>&1; then
      echo "[monitor] eval failed for $name (see eval_$name.log)" >&2
      seen="$seen $name"
      continue
    fi
    "$PY" - "$json" "$name" <<'PY' >> "$OUT"
import json,sys
d=json.load(open(sys.argv[1]))
g=d["quality_gate"]
label=sys.argv[2].replace("ckpt_","")
print(",".join(str(x) for x in [
    label,
    g["passed"],
    round(d["mean_joint_pos_normalised"],4),
    round(g["upright_fraction"],4),
    round(g["foot_flat"],4),
    round(g["head_upright"],4),
    round(g["fell_fraction"],4),
    ("; ".join(g["reasons"]) or "ok").replace(",",";"),
]))
PY
    seen="$seen $name"
  done

  [ $FINAL -eq 1 ] && break
  sleep "$POLL"
done
echo "[monitor] done; scores in $OUT"
