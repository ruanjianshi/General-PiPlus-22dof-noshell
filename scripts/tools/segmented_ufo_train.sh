#!/usr/bin/env bash
# Train UFO in segments, scoring each checkpoint between them.
#
# The posture evaluation needs the GPU, but a 4096-env training run holds
# 14.5 of 15.5 GiB -- there is no room to evaluate alongside it. So training is
# split into segments: run N iterations, stop, evaluate the checkpoint, resume
# from it, repeat. ``UFOLearner.load_checkpoint`` restores the agent, the replay
# buffer and the iteration counters, so a segmented run is equivalent to one
# long run apart from the lost GPU time during each evaluation.
#
# ``algo.iterations`` is an INCREMENT, not an absolute target: the trainer
# computes ``end = self.iteration + run.iterations`` after loading a checkpoint.
# Passing the absolute total here made every segment run the full number again;
# progress is therefore tracked from the checkpoint filenames on disk, which are
# named after the trainer's absolute iteration counter.
#
# The best checkpoint is picked by the posture gate, not by the last iteration:
# the 2026-12-24 run showed FB-CPR-Aux losses improving while the actor
# saturated and posture got worse.
#
# Usage: segmented_ufo_train.sh [total-iterations] [segment-iterations]
set -uo pipefail

TOTAL=${1:-30000}
SEGMENT=${2:-2000}

# Highest iteration actually on disk, or 0 for a fresh run.
latest_iteration() {
  local run_dir=$1
  local newest
  newest=$(ls "$run_dir"/ckpt_*.pt 2>/dev/null | sed 's/.*ckpt_0*\([0-9]*\)\.pt/\1/' | sort -n | tail -1)
  echo "${newest:-0}"
}
PY=/home/sunteng/unilab-run/venv/bin/python
REPO=/home/sunteng/unilab-run
LOGROOT="$REPO/logs/ufo/PiPlusUFO"
STATE="$REPO/segmented_state.json"

cd "$REPO" || exit 1

log() { echo "[$(date '+%H:%M:%S')] $*"; }

# --- first segment: fresh run, capture its directory ---------------------
if [ ! -f "$STATE" ]; then
  log "segment 1: 0 -> $SEGMENT"
  "$PY" -m unilab.scripts.train_ufo \
      task=pi_plus_ufo/mjwarp algo.algorithm=fb algo.num_envs=4096 \
      algo.iterations="$SEGMENT" algo.ckpt_every=1000 algo.log_every=100 \
      training.device=cuda > /tmp/seg_train_1.log 2>&1
  RUN_DIR=$(ls -td "$LOGROOT"/*mjwarp | head -1)
  printf '{"run_dir": "%s"}\n' "$RUN_DIR" > "$STATE"
else
  RUN_DIR=$("$PY" -c "import json;print(json.load(open('$STATE'))['run_dir'])")
fi
log "run dir: $RUN_DIR"

# --- evaluate whatever checkpoints exist ---------------------------------
evaluate_all() {
  for ckpt in "$RUN_DIR"/ckpt_*.pt; do
    [ -f "$ckpt" ] || continue
    name=$(basename "$ckpt" .pt)
    json="$RUN_DIR/eval_$name.json"
    [ -f "$json" ] && continue
    # Do not score a file the trainer may still be flushing.
    [ "$(find "$ckpt" -mmin -1 | wc -l)" -gt 0 ] && continue
    log "evaluating $name"
    if timeout 3600 "$PY" scripts/tools/eval_ufo_tracking.py \
        --ckpt "$ckpt" --num_clips 8 --steps 150 --device cuda --backend mjwarp \
        --output "$json" > "$RUN_DIR/eval_$name.log" 2>&1; then
      "$PY" - "$json" "$name" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
g=d["quality_gate"]
print(f"  {sys.argv[2]}: {'PASS' if g['passed'] else 'FAIL'} "
      f"norm={d['mean_joint_pos_normalised']:.3f} upright={g['upright_fraction']:.2f} "
      f"foot={g['foot_flat']:.2f} head={g['head_upright']:.2f} "
      f"fell={g['fell_fraction']:.2f}"
      + ("" if g["passed"] else "  <- " + "; ".join(g["reasons"])))
PY
    else
      log "  eval failed for $name"
    fi
  done
}

evaluate_all

# --- remaining segments, resuming each time ------------------------------
while true; do
  DONE=$(latest_iteration "$RUN_DIR")
  [ "$DONE" -ge "$TOTAL" ] && break
  REMAIN=$((TOTAL - DONE))
  STEP=$((SEGMENT < REMAIN ? SEGMENT : REMAIN))
  LAST_CKPT=$(ls -t "$RUN_DIR"/ckpt_*.pt 2>/dev/null | head -1)
  [ -z "$LAST_CKPT" ] && { log "no checkpoint to resume from"; break; }

  log "segment: $DONE -> $((DONE + STEP)) (resume $LAST_CKPT)"
  # ``algo.resume`` is a boolean gate; the checkpoint comes from load_run /
  # checkpoint, and load_run accepts an absolute path. ``algo.iterations`` is
  # the number of iterations to run in THIS segment.
  "$PY" -m unilab.scripts.train_ufo \
      task=pi_plus_ufo/mjwarp algo.algorithm=fb algo.num_envs=4096 \
      algo.iterations="$STEP" algo.ckpt_every=1000 algo.log_every=100 \
      training.device=cuda algo.resume=true "algo.load_run=$LAST_CKPT" \
      > "/tmp/seg_train_$((DONE + STEP)).log" 2>&1
  printf '{"run_dir": "%s"}\n' "$RUN_DIR" > "$STATE"
  evaluate_all
done

log "training complete; summary of scored checkpoints:"
"$PY" - "$RUN_DIR" <<'PY'
import json,glob,os,sys
rows=[]
for p in sorted(glob.glob(os.path.join(sys.argv[1],"eval_ckpt_*.json"))):
    d=json.load(open(p)); g=d["quality_gate"]
    rows.append((g["passed"], d["mean_joint_pos_normalised"], os.path.basename(p), g["reasons"]))
rows.sort(key=lambda r: (not r[0], r[1]))
print(f"{'':6s} {'norm':>8s}  checkpoint")
for passed,norm,name,reasons in rows:
    print(f"{'PASS' if passed else 'FAIL':6s} {norm:8.3f}  {name}"
          + ("" if passed else "  " + "; ".join(reasons)))
best=[r for r in rows if r[0]]
print("\nBEST PASSING:", best[0][2] if best else "none -- every checkpoint failed the gate")
PY
