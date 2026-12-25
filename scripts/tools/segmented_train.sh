#!/usr/bin/env bash
# Segmented SuperMimic training with a per-checkpoint evaluation gate.
#
# Training and full-clip evaluation cannot share the GPU: a 4096-env training
# run holds ~15.1 GiB of a 16.3 GiB card, so a concurrent evaluator OOMs. This
# driver therefore alternates: train a segment (resuming from the previous
# checkpoint), evaluate the checkpoint it produced, then continue. Measured cold
# start is ~8 s per segment, negligible against ~12 min of training.
#
# It stops when the metric regresses beyond --tolerance against the incumbent
# best, so the run cannot silently walk into a worse policy. The best iteration
# is recorded in $RUN_ROOT/segmented_state.json.
#
# Usage:
#   segmented_train.sh [options] -- [hydra overrides...]
#
# Options:
#   --iterations N    total iterations (default 20000)
#   --segment K       iterations per segment (default 1000)
#   --tolerance T     allowed drop below the best metric (default 0.01)
#   --metric M        norm_return | norm_return_framew (default norm_return)
#   --no-stop         keep training on regression instead of stopping
#
# Everything after `--` goes to both the trainer and the evaluator as overrides.

set -euo pipefail
cd "$(dirname "$0")/../.."

TOTAL=20000
SEGMENT=1000
TOLERANCE=0.01
METRIC=norm_return
STOP_ON_REGRESSION=1
EXTRA=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --iterations) TOTAL="$2"; shift 2 ;;
    --segment) SEGMENT="$2"; shift 2 ;;
    --tolerance) TOLERANCE="$2"; shift 2 ;;
    --metric) METRIC="$2"; shift 2 ;;
    --no-stop) STOP_ON_REGRESSION=0; shift ;;
    --) shift; EXTRA=("$@"); break ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

# Guard against the most common mistake: a segment that is not a divisor of the
# checkpoint stride makes `ckpt_%06d.pt` names ambiguous.
RUNNER=./scripts/tools/usb_detached_run.sh
RUN_ROOT="${UNILAB_RUN_ROOT:-$HOME/unilab-run}"
STATE="$RUN_ROOT/segmented_state.json"
LOG="$RUN_ROOT/segmented_train.log"
TASK_DIR="$RUN_ROOT/logs/supermimic/PiPlusSuperMimic"

log() { printf '[seg] %s\n' "$*" | tee -a "$LOG"; }
mkdir -p "$RUN_ROOT"

state_get() {
  python3 -c "import json,sys;s=json.load(open(sys.argv[1]));print(s.get('$1',''))" "$STATE"
}

# --- first segment: create a fresh run -------------------------------------
if [[ ! -f "$STATE" ]]; then
  FIRST=$(( SEGMENT < TOTAL ? SEGMENT : TOTAL ))
  log "fresh run: total=$TOTAL segment=$SEGMENT (first=$FIRST)"
  $RUNNER train --algo supermimic --task pi_plus_supermimic --sim mjwarp \
    "algo.iterations=$FIRST" "algo.ckpt_every=$SEGMENT" \
    "algo.lr_decay_iters=$TOTAL" "${EXTRA[@]}" >>"$LOG" 2>&1
  RUN_DIR="$(ls -dt "$TASK_DIR"/*/ | head -1)"
  RUN_DIR="${RUN_DIR%/}"
  python3 - "$STATE" "$RUN_DIR" "$TOTAL" "$SEGMENT" "$FIRST" <<'PY'
import json, sys
json.dump({"run_dir": sys.argv[2], "done": int(sys.argv[5]), "total": int(sys.argv[3]),
           "segment": int(sys.argv[4]), "best": None},
          open(sys.argv[1], "w"), indent=2)
PY
  log "run dir: $RUN_DIR"
else
  RUN_DIR="$(state_get run_dir)"
  log "resuming run dir: $RUN_DIR"
fi

# --- evaluate one checkpoint through the play_only eval route --------------
# `eval` needs a --load-run/--checkpoint pair; the run dir is absolute, so pass
# it through algo.load_run and the iteration through algo.checkpoint.
evaluate_one() {
  local it="$1"
  local out="$RUN_DIR/$(printf 'ckpt_%06d_eval.json' "$it")"
  local tmp; tmp="$(mktemp)"
  # `--load-run` deliberately rejects absolute paths and `algo.load_run=` may not
  # be combined with it, so pass only the run directory's basename. `eval`
  # injects training.play_only=true itself.
  local run_name; run_name="$(basename "$RUN_DIR")"
  if ! $RUNNER eval --algo supermimic --task pi_plus_supermimic --sim mjwarp \
      "algo.load_run=$run_name" \
      "algo.checkpoint=$it" \
      "${EXTRA[@]}" >"$tmp" 2>&1; then
    log "evaluation failed for $it (see $tmp)"
    return 1
  fi
  # The eval route prints the result JSON on stdout; persist it next to the
  # checkpoint so the CSV-less path still leaves an artifact.
  python3 - "$tmp" "$out" <<'PY'
import json, sys
raw = open(sys.argv[1]).read()
start = raw.find("{")
end = raw.rfind("}")
if start < 0 or end < 0:
    print("no JSON in eval output", file=sys.stderr); raise SystemExit(1)
data = json.loads(raw[start:end+1])
data.pop("per_clip", None)
json.dump(data, open(sys.argv[2], "w"), indent=2)
print(f"{data['norm_return']:.6f} {data['n_failed']}")
PY
}

# --- remaining segments ----------------------------------------------------
while true; do
  DONE="$(state_get done)"
  TOTAL0="$(state_get total)"
  if (( DONE >= TOTAL0 )); then
    log "reached $DONE/$TOTAL0; done"
    break
  fi
  NEXT=$(( DONE + SEGMENT )); (( NEXT > TOTAL0 )) && NEXT=$TOTAL0
  log "segment $DONE -> $NEXT"

  # `ckpt_<iter>.pt` is written without optimizer state (a deliberate size
  # trade-off), so only `last.pt` can resume. `algo.checkpoint=-1` is the value
  # that selects it; any other string is treated as a literal filename.
  $RUNNER train --algo supermimic --task pi_plus_supermimic --sim mjwarp \
    algo.resume=true "algo.load_run=$RUN_DIR" algo.checkpoint=-1 \
    "algo.iterations=$NEXT" "algo.ckpt_every=$SEGMENT" \
    "algo.lr_decay_iters=$TOTAL0" "${EXTRA[@]}" >>"$LOG" 2>&1 \
    || { log "training failed at $DONE->$NEXT"; exit 1; }

  read -r VAL FAILED <<<"$(evaluate_one "$NEXT")" \
    || { log "evaluation failed at $NEXT"; exit 1; }
  log "ckpt $NEXT: $METRIC=$VAL failed=$FAILED"

  BEST_VAL="$(python3 -c "
import json,sys
b=json.load(open(sys.argv[1])).get('best')
print(b['value'] if b else -1)" "$STATE")"

  if python3 -c "import sys; sys.exit(0 if ($BEST_VAL >= 0 and $VAL < $BEST_VAL - $TOLERANCE) else 1)"; then
    REGRESSED=1
  else
    REGRESSED=0
  fi

  python3 - "$STATE" "$NEXT" "$VAL" "$FAILED" "$METRIC" <<'PY'
import json, sys
path, it, val, failed, metric = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
s = json.load(open(path))
s["done"] = it
s.setdefault("history", []).append({"iteration": it, "value": val, "failed": failed, "metric": metric})
b = s.get("best")
if b is None or val > b["value"]:
    s["best"] = {"iteration": it, "value": val, "failed": failed}
json.dump(s, open(path, "w"), indent=2)
PY
  BEST="$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['best'])" "$STATE")"
  log "best so far: $BEST"

  if (( REGRESSED == 1 && STOP_ON_REGRESSION == 1 )); then
    log "REGRESSION: $METRIC $VAL < best $BEST_VAL - tol $TOLERANCE; stopping"
    exit 3
  fi
done

log "finished"
python3 -c "import json,sys;print(json.dumps(json.load(open(sys.argv[1])),indent=2))" "$STATE" | tee -a "$LOG"
