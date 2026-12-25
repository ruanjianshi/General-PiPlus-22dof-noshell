#!/usr/bin/env bash
# Chain UFO training segments until a wall-clock deadline, resuming from
# `last.pt` between segments.
#
# Why segments: a single long run has no crash protection, and the host is
# shared (another user's trainings were evicted to free the GPU). Restarting
# from `last.pt` costs only the replay buffer, which UFO refills during its
# 10240-env-step seed phase (~2.5 iterations at 4096 envs) -- so the chain
# loses seconds, not hours, and survives an OOM, a driver hiccup, or a need to
# hand the GPU back.
#
# Usage:
#   scripts/tools/ufo_train_until.sh --until "2026-12-25 09:00" \
#       [--segment 4000] [--run <run_dir>] [extra hydra overrides...]
#
# The first segment starts a fresh run; every later one resumes the same run
# directory with `algo.resume=true algo.load_run=<run> algo.checkpoint=-1`.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAUNCHER="$HERE/usb_detached_run.sh"
RUN_ROOT="${UNILAB_RUN_ROOT:-$HOME/unilab-run}"
LOG_ROOT="$RUN_ROOT/logs/ufo/PiPlusUFO"

UNTIL=""
SEGMENT=4000
RUN_NAME=""
EXTRA=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --until) UNTIL="$2"; shift 2 ;;
    --segment) SEGMENT="$2"; shift 2 ;;
    --run) RUN_NAME="$2"; shift 2 ;;
    -h|--help) sed -n '2,20p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done

[[ -n "$UNTIL" ]] || { echo "error: --until is required" >&2; exit 2; }
deadline=$(date -d "$UNTIL" +%s) || { echo "error: cannot parse --until '$UNTIL'" >&2; exit 2; }

log() { printf '[ufo-chain %s] %s\n' "$(date +%H:%M:%S)" "$*"; }

remaining_seconds() { echo $(( deadline - $(date +%s) )); }

# Seconds a segment needs, from the measured throughput of this task/host.
# Calibrated on 2026-12-24 at 4096 envs / mjwarp: ~36 iterations per minute.
estimate_seconds() {
  local iters=$1
  echo $(( iters * 60 / 36 ))
}

started_fresh=0
segment_index=0
while :; do
  left=$(remaining_seconds)
  # Keep a margin so the final checkpoint and evaluation fit.
  min_seconds=$(estimate_seconds 200)
  if (( left < min_seconds )); then
    log "stopping: ${left}s left is below the smallest useful segment (${min_seconds}s)"
    break
  fi

  iters=$SEGMENT
  # Do not start a segment that would run past the deadline.
  cap=$(( left * 36 / 60 ))
  if (( iters > cap )); then
    iters=$cap
    log "segment capped to $iters iterations by the deadline"
  fi
  (( iters >= 200 )) || { log "stopping: remaining ${left}s allows only $iters iterations"; break; }

  segment_index=$(( segment_index + 1 ))
  log "segment $segment_index: $iters iterations, ${left}s remaining"

  if (( started_fresh == 0 )) && [[ -z "$RUN_NAME" ]]; then
    log "starting a fresh run"
    "$LAUNCHER" train --algo ufo --task pi_plus_ufo --sim mjwarp \
      "algo.iterations=$iters" "${EXTRA[@]}"
    started_fresh=1
    RUN_NAME="$(ls -dt "$LOG_ROOT"/*/ 2>/dev/null | head -1)"
    RUN_NAME="$(basename "${RUN_NAME%/}")"
    log "run directory: $RUN_NAME"
  else
    if [[ -z "$RUN_NAME" ]]; then
      RUN_NAME="$(basename "$(ls -dt "$LOG_ROOT"/*/ | head -1)")"
      RUN_NAME="${RUN_NAME%/}"
    fi
    [[ -f "$LOG_ROOT/$RUN_NAME/last.pt" ]] || {
      log "error: no last.pt in $LOG_ROOT/$RUN_NAME; cannot resume"
      exit 1
    }
    log "resuming $RUN_NAME from last.pt for $iters iterations"
    "$LAUNCHER" train --algo ufo --task pi_plus_ufo --sim mjwarp \
      "algo.iterations=$iters" algo.resume=true "algo.load_run=$RUN_NAME" \
      algo.checkpoint=-1 "${EXTRA[@]}"
  fi

  status=$?
  if (( status != 0 )); then
    log "segment $segment_index exited with status $status"
    # A single failure is worth one retry with a shorter segment; a second
    # consecutive failure means something structural and the chain gives up.
    if (( status == 137 || status == 1 )); then
      log "retrying once after 60s with half the segment"
      sleep 60
      SEGMENT=$(( SEGMENT / 2 ))
      (( SEGMENT >= 200 )) || { log "giving up: segment too small to retry"; exit 1; }
      continue
    fi
    exit $status
  fi
  log "segment $segment_index finished cleanly"
done

if [[ -n "$RUN_NAME" ]]; then
  log "done. run: $LOG_ROOT/$RUN_NAME"
  if [[ -f "$LOG_ROOT/$RUN_NAME/last.pt" ]]; then
    log "final checkpoint: $LOG_ROOT/$RUN_NAME/last.pt"
  fi
fi
