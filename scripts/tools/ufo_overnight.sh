#!/usr/bin/env bash
# Overnight UFO run: train continuously until a deadline, then evaluate the
# result and write a short report. Designed to be started with nohup so the
# session can end.
#
# Usage:
#   nohup scripts/tools/ufo_overnight.sh \
#       --until "2026-12-25 09:00" --report "$HOME/unilab-run/overnight_report.md" &
#
# Stages:
#   1. If a run is already training, wait for it (it was started by hand).
#   2. Chain further segments via ufo_train_until.sh until the deadline.
#   3. Evaluate the final checkpoint with both probes and write the report.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAUNCHER="$HERE/usb_detached_run.sh"
CHAIN="$HERE/ufo_train_until.sh"
RUN_ROOT="${UNILAB_RUN_ROOT:-$HOME/unilab-run}"
LOG_ROOT="$RUN_ROOT/logs/ufo/PiPlusUFO"

UNTIL=""
REPORT="$RUN_ROOT/overnight_report.md"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --until) UNTIL="$2"; shift 2 ;;
    --report) REPORT="$2"; shift 2 ;;
    -h|--help) sed -n '2,12p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

[[ -n "$UNTIL" ]] || { echo "error: --until is required" >&2; exit 2; }
deadline=$(date -d "$UNTIL" +%s) || { echo "error: cannot parse --until" >&2; exit 2; }

log() { printf '[ufo-overnight %s] %s\n' "$(date +%H:%M:%S)" "$*"; }

# 1. Wait for any run that is already training (started outside this script).
log "waiting for any in-flight UFO training to finish"
while pgrep -f "train_ufo.py" >/dev/null 2>&1; do
  sleep 120
done
log "no UFO trainer running"

RUN_DIR="$(ls -dt "$LOG_ROOT"/*/ 2>/dev/null | head -1)"
[[ -n "$RUN_DIR" ]] || { log "error: no UFO run directory found"; exit 1; }
RUN_DIR="${RUN_DIR%/}"
RUN_NAME="$(basename "$RUN_DIR")"
log "latest run: $RUN_NAME"

# 2. Keep training until the deadline.
left=$(( deadline - $(date +%s) ))
if (( left > 1800 )); then
  log "chaining further segments until $UNTIL (${left}s remaining)"
  # One long segment: resume is nearly free here (the seed phase is 10240 env
  # steps, ~2.5 iterations at 4096 envs), so there is no reason to pay the
  # buffer refill more than once. The chain script still caps the segment to
  # the deadline.
  "$CHAIN" --until "$UNTIL" --segment 20000 --run "$RUN_NAME"
else
  log "less than 30 minutes left; skipping further training"
fi

# 3. Evaluate whatever `last.pt` holds now.
CKPT="$RUN_DIR/last.pt"
[[ -f "$CKPT" ]] || { log "error: no $CKPT to evaluate"; exit 1; }

log "evaluating $CKPT"
PROBE_JSON="$RUN_ROOT/final_probe.json"
TRACK_JSON="$RUN_ROOT/final_tracking.json"
"$LAUNCHER" exec python scripts/tools/ablate_ufo.py --ckpt "$CKPT" --device cpu \
  > "$PROBE_JSON" 2>"$RUN_ROOT/final_probe.err" || log "probe failed; see final_probe.err"
"$LAUNCHER" exec python scripts/tools/eval_ufo_tracking.py --ckpt "$CKPT" \
  --backend mujoco --num_clips 20 --steps 100 --device cpu --with-zero-baseline \
  --output "$TRACK_JSON" > "$RUN_ROOT/final_tracking.log" 2>&1 \
  || log "tracking eval failed; see final_tracking.log"

python3 - "$RUN_DIR" "$PROBE_JSON" "$TRACK_JSON" "$REPORT" <<'PY'
import json, sys
from pathlib import Path

run_dir, probe_path, track_path, report_path = (Path(p) for p in sys.argv[1:5])

def load(p):
    try:
        text = p.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    # The probe prints warp kernel chatter before its JSON object.
    start = text.find("{")
    if start < 0:
        return None
    try:
        return json.loads(text[start:])
    except json.JSONDecodeError:
        return None

probe = load(probe_path)
track = load(track_path)

lines = ["# UFO overnight run", ""]
lines.append(f"- run dir: `{run_dir}`")
rows = run_dir / "train_log.csv"
if rows.is_file():
    data = rows.read_text(encoding="utf-8").strip().splitlines()
    if len(data) > 1:
        last = data[-1].split(",")
        head = data[0].split(",")
        final = dict(zip(head, last))
        lines.append(f"- iterations: {final.get('iteration')}")
        lines.append(f"- env steps: {final.get('env_steps')}")
        lines.append(f"- fb_loss: {final.get('fb_loss')}")
        lines.append(f"- disc_loss: {final.get('disc_loss')}")
        lines.append(f"- Q_fb: {final.get('Q_fb')}")
        lines.append(f"- Q_discriminator: {final.get('Q_discriminator')}")
lines.append("")

lines += ["## Responsiveness", ""]
if probe:
    lines += [
        f"- responsive: **{probe.get('responsive')}**",
        f"- saturated_fraction: {probe.get('saturated_fraction'):.3f}",
        f"- action_std_across_prompts: {probe.get('action_std_across_prompts'):.3f}",
    ]
else:
    lines.append("- probe produced no result (see final_probe.err)")
lines.append("")

lines += ["## Tracking", ""]
if track:
    lines += [
        f"- mean_joint_pos_normalised: **{track.get('mean_joint_pos_normalised'):.3f}**",
        f"- zero-action baseline: {track.get('zero_baseline', {}).get('mean_joint_pos_normalised', float('nan')):.3f}",
        f"- beats_zero_baseline: **{track.get('beats_zero_baseline')}**",
        f"- mean_gravity_mse: {track.get('mean_gravity_mse'):.3f}",
        "",
        "| clip | normalised | gravity |",
        "|---|---:|---:|",
    ]
    for clip in track.get("per_clip", []):
        lines.append(
            f"| {clip['clip']} | {clip['joint_pos_normalised']:.3f} | {clip['gravity_mse']:.3f} |"
        )
else:
    lines.append("- tracking eval produced no result (see final_tracking.log)")

report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"report: {report_path}")
PY

log "overnight pipeline complete; report at $REPORT"
