#!/usr/bin/env bash
# Detach UniLab training from the exFAT USB stick.
#
# The USB copy is the source of truth for code, but it must not be a runtime
# dependency: UniLab is installed editable (``unilab.pth`` -> <USB>/src) and the
# task configs resolve assets relative to the working directory, so deleting the
# stick mid-run would break both. This helper mirrors the code to a native
# filesystem, installs the environment against that mirror, runs training there,
# and copies the finished run directories back to the USB layout afterwards.
#
# Layout:
#   USB_ROT   = <usb>/UniLab                     (source of truth, logs/ lives here)
#   RUN_ROOT  = $HOME/unilab-run                  (mirror; logs/ is written here)
#   VENV      = $HOME/venvs/unilab-detached       (env installed against the mirror)
#
# Subcommands:
#   prepare            mirror code from the USB and sync the environment
#   train ARGS...      run `uv run train ARGS...` inside the mirror
#   train-bg ARGS...   same, but in the background with a pid file
#   eval ARGS...       run `uv run eval ARGS...` inside the mirror
#   exec CMD...        run an arbitrary command in the mirror (for scripts)
#   collect [--prune]  copy RUN_ROOT/logs/ back to USB/logs/ (exact run layout)
#   status             show paths, lock state and un-collected runs
#   verify             prove detachment: hide the USB mount, then train 1 iteration
#
# Environment overrides:
#   UNILAB_USB_ROOT, UNILAB_RUN_ROOT, UNILAB_VENV, UNILAB_PYTHON, UNILAB_EXTRAS
#
# The defaults below match this workstation; set the variables for another host.

set -euo pipefail

USB_ROOT="${UNILAB_USB_ROOT:-/media/sunteng/B6BA-BC4D/UniLab}"

# The mac and Linux hosts share the stick but must never share a mirror or a
# venv: the mirrors carry host-specific builds. Default to a per-host run root
# so switching hosts cannot clobber the other side's environment.
host_default_run_root() {
  case "$(uname -s)" in
    Darwin) echo "$HOME/unilab-run-mac" ;;
    *) echo "$HOME/unilab-run" ;;
  esac
}
RUN_ROOT="${UNILAB_RUN_ROOT:-$(host_default_run_root)}"
VENV="${UNILAB_VENV:-$RUN_ROOT/venv}"
PYTHON_VERSION="${UNILAB_PYTHON:-3.12}"
# Space-separated list, e.g. UNILAB_EXTRAS="mujoco mjwarp". The SuperMimic
# default backend is mjwarp, which needs both extras: mujoco supplies the
# bindings mujoco_warp imports, and mjwarp supplies the Warp runtime.
EXTRAS="${UNILAB_EXTRAS:-mujoco mjwarp}"
LOCK="$RUN_ROOT/.run.lock"
PID_FILE="$RUN_ROOT/.run.pid"

# Only what is needed to build and run the trainer. `logs/` and `.git/` stay on
# the USB; `deploy/` and `docs/` are not runtime inputs.
CODE_PATHS=(
  src
  tests
  scripts
  pyproject.toml
  uv.lock
  uv.rocm.lock
  pyproject.rocm.toml
  Makefile
  README.md
  README_zh.md
  AGENTS.md
  # `project.license-files = ["LICENSE"]` is required to build the wheel.
  LICENSE
  .rlboard
)
RSYNC_OPTS=(
  -rlt
  --no-perms
  --no-owner
  --no-group
  --chmod=Du=rwx,Dgo=rx,Fu=rw,Fgo=r
  --exclude=__pycache__/
  --exclude='*.pyc'
)

msg() { printf '[detached] %s\n' "$*"; }
die() { printf '[detached] ERROR: %s\n' "$*" >&2; exit 1; }

require_usb() {
  [[ -d "$USB_ROOT" ]] || die "USB checkout not found at $USB_ROOT (set UNILAB_USB_ROOT)"
  [[ -f "$USB_ROOT/pyproject.toml" ]] || die "$USB_ROOT does not look like a UniLab checkout"
}

require_mirror() {
  [[ -d "$RUN_ROOT/src/unilab" ]] || die "no mirror at $RUN_ROOT; run '$0 prepare' first"
}

acquire_lock() {
  mkdir -p "$RUN_ROOT"
  if [[ -f "$LOCK" ]]; then
    local owner="?"
    [[ -f "$LOCK" ]] && owner="$(cat "$LOCK" 2>/dev/null || echo '?')"
    if kill -0 "$owner" 2>/dev/null; then
      die "another detached run is active (pid $owner, lock $LOCK)"
    fi
    msg "removing stale lock from pid $owner"
    rm -f "$LOCK"
  fi
  printf '%s\n' "$$" > "$LOCK"
  trap 'rm -f "$LOCK" "$PID_FILE"' EXIT
}

# --- prepare ---------------------------------------------------------------

cmd_prepare() {
  require_usb
  if [[ -f "$LOCK" ]]; then
    local owner; owner="$(cat "$LOCK" 2>/dev/null || echo '?')"
    if kill -0 "$owner" 2>/dev/null; then
      die "a detached run (pid $owner) is active; prepare would change code under it."
    fi
    rm -f "$LOCK"
  fi

  mkdir -p "$RUN_ROOT"
  msg "mirroring code $USB_ROOT -> $RUN_ROOT"
  for path in "${CODE_PATHS[@]}"; do
    [[ -e "$USB_ROOT/$path" ]] || continue
    rsync "${RSYNC_OPTS[@]}" --delete "$USB_ROOT/$path" "$RUN_ROOT/"
  done
  # exFAT reports every file as 0755 and drops the exec bit semantics; restore it
  # on the shell entrypoints so the mirror behaves like the checkout.
  find "$RUN_ROOT/scripts" -name '*.sh' -exec chmod +x {} + 2>/dev/null || true

  local extra_args=()
  local extra
  for extra in $EXTRAS; do
    extra_args+=(--extra "$extra")
  done

  msg "syncing environment into $VENV (python $PYTHON_VERSION, extras: $EXTRAS)"
  UV_PROJECT_ENVIRONMENT="$VENV" uv sync --project "$RUN_ROOT" \
    --python "$PYTHON_VERSION" "${extra_args[@]}"

  # `uv sync` skips reinstalling an already-satisfied editable package, so an
  # environment that was moved here (or built elsewhere) keeps the old absolute
  # shebang in bin/train, bin/eval, ... and every entry point dies with
  # "Failed to spawn". Force the editable reinstall whenever a stale path is found.
  if grep -qsl "unilab" "$VENV"/bin/train "$VENV"/bin/eval 2>/dev/null &&
     ! grep -q "$VENV/bin/python" "$VENV/bin/train" 2>/dev/null; then
    msg "entry points reference a stale interpreter; reinstalling the editable package"
    UV_PROJECT_ENVIRONMENT="$VENV" uv sync --project "$RUN_ROOT" \
      --python "$PYTHON_VERSION" "${extra_args[@]}" --reinstall-package unilab
  fi

  local resolved
  resolved="$(cd "$RUN_ROOT" && UV_PROJECT_ENVIRONMENT="$VENV" uv run --no-sync \
    python -c 'import unilab, pathlib; print(pathlib.Path(unilab.__file__).resolve())')"
  case "$resolved" in
    "$RUN_ROOT"/*) msg "unilab imports from the mirror: $resolved" ;;
    "$USB_ROOT"/*) die "environment still imports unilab from the USB ($resolved). Refusing: an unplug would break runs." ;;
    *) die "unexpected unilab import location: $resolved" ;;
  esac
  msg "prepare: done"
}

# --- run -------------------------------------------------------------------

_in_mirror() {
  require_mirror
  acquire_lock
  cd "$RUN_ROOT"
  export UV_PROJECT_ENVIRONMENT="$VENV"
  "$@"
}

cmd_train() {
  _in_mirror uv run --no-sync train "$@"
}

cmd_eval() {
  _in_mirror uv run --no-sync eval "$@"
}

cmd_exec() {
  [[ $# -gt 0 ]] || die "exec needs a command"
  # Route through the venv's own interpreter so `python -c ...` and script
  # invocations resolve against the mirror, not whatever is on PATH.
  if [[ "$1" == python || "$1" == python3 ]]; then
    shift
    _in_mirror "$VENV/bin/python" "$@"
  else
    _in_mirror "$@"
  fi
}

cmd_train_bg() {
  require_mirror
  mkdir -p "$RUN_ROOT"
  local log="$RUN_ROOT/train-bg.log"
  msg "starting detached training in the background; log: $log"
  # The child re-enters this script (so it takes the lock itself) and survives
  # the caller and the USB being unplugged.
  nohup setsid "$0" train "$@" >"$log" 2>&1 &
  local pid=$!
  printf '%s\n' "$pid" > "$PID_FILE"
  msg "pid $pid; watch with: tail -f $log ; stop with: kill $pid"
}

# --- collect ---------------------------------------------------------------

cmd_collect() {
  require_usb
  require_mirror
  local prune=0
  [[ "${1:-}" == "--prune" ]] && prune=1

  local src="$RUN_ROOT/logs"
  [[ -d "$src" ]] || die "no logs at $src (nothing has been trained from the mirror yet)"

  mkdir -p "$USB_ROOT/logs"
  msg "copying $src -> $USB_ROOT/logs"
  rsync "${RSYNC_OPTS[@]}" --info=progress2 "$src/" "$USB_ROOT/logs/"

  msg "archived run directories:"
  local task_dir count
  for task_dir in "$src"/*/*/; do
    [[ -d "$task_dir" ]] || continue
    count=0
    for run in "$task_dir"*/; do
      [[ -d "$run" ]] || continue
      count=$((count + 1))
    done
    msg "  ${task_dir#"$src"/} ($count runs)"
  done

  if [[ $prune -eq 1 ]]; then
    msg "--prune: removing archived runs from the mirror"
    rsync "${RSYNC_OPTS[@]}" --info=progress2 "$src/" "$USB_ROOT/logs/" >/dev/null
    find "$src" -mindepth 2 -maxdepth 2 -type d -exec rm -rf {} + 2>/dev/null || true
  fi
  msg "collect: done"
}

# --- status ----------------------------------------------------------------

cmd_status() {
  msg "usb root : $USB_ROOT $( [[ -d $USB_ROOT ]] && echo '(present)' || echo '(MISSING)' )"
  msg "run root : $RUN_ROOT $( [[ -d $RUN_ROOT ]] && echo '(present)' || echo '(missing)' )"
  msg "venv     : $VENV"
  if [[ -f "$LOCK" ]]; then
    local owner; owner="$(cat "$LOCK" 2>/dev/null || echo '?')"
    if kill -0 "$owner" 2>/dev/null; then
      msg "lock     : active (pid $owner)"
    else
      msg "lock     : stale (pid $owner)"
    fi
  else
    msg "lock     : idle"
  fi
  if [[ -d "$RUN_ROOT/logs" ]]; then
    msg "mirror runs:"
    local d
    for d in "$RUN_ROOT/logs"/*/*/; do
      [[ -d "$d" ]] || continue
      msg "  ${d#"$RUN_ROOT/logs"/}"
    done
  fi
}

# --- verify ----------------------------------------------------------------

cmd_verify() {
  require_usb
  cmd_prepare

  local body
  body="$(mktemp "${TMPDIR:-/tmp}/unilab-detach-verify.XXXXXX.sh")"
  cat >"$body" <<'INNER'
set -euo pipefail
USB_ROOT="$1"; RUN_ROOT="$2"; VENV="$3"
# Overmount the USB checkout with an empty tmpfs inside this mount namespace:
# any path under it now fails, exactly like a pulled stick, while the real
# mount stays intact for the host.
mount -t tmpfs tmpfs "$USB_ROOT"
if compgen -G "$USB_ROOT/*" >/dev/null; then
  echo "[verify] ERROR: USB checkout still visible after masking" >&2
  exit 1
fi
echo "[verify] USB checkout masked at $USB_ROOT"
cd "$RUN_ROOT"
UV_PROJECT_ENVIRONMENT="$VENV" uv run --no-sync train \
  --algo supermimic --task pi_plus_supermimic --sim mujoco \
  training.device=cpu algo.num_envs=2 algo.iterations=1 \
  algo.buffer_steps=64 algo.utd=1.0 algo.horizon=4 algo.z_dim=8 \
  "algo.wm_hidden=[32,32,32]" "algo.policy_hidden=[32,32,32]" \
  "algo.critic_hidden=[16,16]" algo.wm_window=2 algo.wm_batches=1 \
  algo.wm_batch=32 algo.pi_batch=32 algo.critic_epochs=1 \
  algo.critic_minibatches=1 algo.amp=none algo.compile=false \
  algo.critic_update=eager algo.wm_graph=false algo.policy_graph=false \
  algo.optimizer_graph=false algo.collect_graph=false \
  algo.stats_on_device=false algo.log_backend=no_print \
  env.commands.motion.compile=false training.log_root="$RUN_ROOT/verify-logs"
echo "[verify] training finished with the USB hidden"
INNER
  chmod +x "$body"

  msg "running a 1-iteration smoke train with the USB path masked"
  local rc=0
  unshare -Urm --fork bash "$body" "$USB_ROOT" "$RUN_ROOT" "$VENV" || rc=$?
  rm -f "$body"
  if [[ $rc -eq 0 ]]; then
    msg "verify: PASSED -- training does not depend on the USB stick"
  else
    msg "verify: FAILED (exit $rc)"
    exit "$rc"
  fi
}

# --- dispatch --------------------------------------------------------------

cmd="${1:-}"
[[ $# -gt 0 ]] && shift || true
case "$cmd" in
  prepare) cmd_prepare "$@" ;;
  train) cmd_train "$@" ;;
  train-bg) cmd_train_bg "$@" ;;
  eval) cmd_eval "$@" ;;
  exec) cmd_exec "$@" ;;
  collect) cmd_collect "$@" ;;
  status) cmd_status "$@" ;;
  verify) cmd_verify "$@" ;;
  -h|--help|help|"")
    sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'
    ;;
  *) die "unknown subcommand '$cmd' (try: prepare|train|train-bg|eval|exec|collect|status|verify)" ;;
esac
