#!/usr/bin/env bash
# Prepare this checkout for whichever host is attached, and for handing it back.
#
# The project lives on an exFAT stick shared by a macOS and a Linux machine. exFAT
# carries no POSIX permission bits, so the two systems disagree about what every
# file's mode "should" be, and git reports a whole-tree modification with
# core.fileMode=true. The venv also cannot live on the stick (no symlinks) and
# must not be shared between hosts.
#
# Usage:
#   usb_switch_host.sh init           first-time setup on this host (idempotent)
#   usb_switch_host.sh doctor         report host/backend/permission problems
#   usb_switch_host.sh park           before unplugging: make the tree read-only-safe
#   usb_switch_host.sh restore        after plugging back in: make it writable again
#
# What `init` does:
#   * core.fileMode=false      -> the fake whole-tree diff disappears
#   * core.ignorecase=true     -> macOS case-insensitive volume agrees with git
#   * .gitattributes normalization for text files on a shared volume
#   * host-specific detached run root, so the Mac and Linux mirrors never mix

set -euo pipefail

USB_ROOT="${UNILAB_USB_ROOT:-/media/sunteng/B6BA-BC4D/UniLab}"

msg() { printf '[switch-host] %s\n' "$*"; }
die() { printf '[switch-host] ERROR: %s\n' "$*" >&2; exit 1; }

host_os() {
  case "$(uname -s)" in
    Darwin) echo mac ;;
    Linux) echo linux ;;
    *) echo "unknown:$(uname -s)" ;;
  esac
}

# Separate run roots per host: the mirrors hold different builds and must never
# be shared, and only one host is ever attached at a time.
host_run_root() {
  case "$(host_os)" in
    mac) echo "${UNILAB_RUN_ROOT:-$HOME/unilab-run-mac}" ;;
    *) echo "${UNILAB_RUN_ROOT:-$HOME/unilab-run}" ;;
  esac
}

cmd_init() {
  local os; os="$(host_os)"
  [[ -d "$USB_ROOT/.git" ]] || die "$USB_ROOT is not a git checkout (set UNILAB_USB_ROOT)"
  cd "$USB_ROOT"

  git config core.fileMode false
  msg "core.fileMode=false (exFAT has no POSIX modes; kills the fake whole-tree diff)"
  if [[ "$os" == mac ]]; then
    git config core.ignorecase true
    msg "core.ignorecase=true (macOS volume is case-insensitive)"
  else
    # A previous macOS session may have left this set in the shared .git/config.
    git config core.ignorecase false
  fi

  if ! grep -q "text=auto" .gitattributes 2>/dev/null; then
    printf '# Shared exFAT volume: normalize line endings across macOS and Linux.\n* text=auto\n*.sh text eol=lf\n*.py text eol=lf\n*.md text eol=lf\n' >> .gitattributes
    msg "added .gitattributes text normalization"
  fi

  local run_root; run_root="$(host_run_root)"
  mkdir -p "$run_root"
  msg "run root for this host: $run_root"

  case "$os" in
    mac)
      local ver; ver="$(sw_vers -productVersion 2>/dev/null || echo '?')"
      msg "host: macOS $ver ($(uname -m))"
      msg "GPU path: MPS/CPU only. Full SuperMimic/UFO runs need the Linux CUDA host."
      msg "  SuperMimic smoke on macOS must use training.device=cpu (Muon fails on MPS)."
      ;;
    linux)
      if command -v nvidia-smi >/dev/null 2>&1; then
        msg "host: Linux, GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
      else
        msg "host: Linux, no nvidia-smi found (CPU only)"
      fi
      ;;
  esac
  msg "init: done"
}

cmd_doctor() {
  local os; os="$(host_os)"
  msg "host os     : $os ($(uname -m))"
  msg "usb root    : $USB_ROOT $( [[ -d $USB_ROOT ]] && echo present || echo MISSING )"
  msg "run root    : $(host_run_root)"
  if [[ -d "$USB_ROOT/.git" ]]; then
    msg "git fileMode: $(cd "$USB_ROOT" && git config --get core.fileMode || echo unset)"
    msg "git ignorecase: $(cd "$USB_ROOT" && git config --get core.ignorecase || echo unset)"
    local dirty
    dirty="$(cd "$USB_ROOT" && git status --porcelain | wc -l)"
    msg "git dirty entries: $dirty"
    if [[ "$dirty" -gt 50 ]]; then
      msg "  WARNING: a large count usually means core.fileMode is still true."
      msg "  Run: $0 init"
    fi
  fi
  case "$os" in
    mac)
      msg "mujoco extra: requires Python >= 3.11 (3.12 recommended)"
      msg "Supermimic/'UFO' GPU training: not supported on MPS; use the Linux host"
      ;;
    linux)
      if command -v nvidia-smi >/dev/null 2>&1; then
        msg "gpu: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
      else
        msg "gpu: none detected"
      fi
      ;;
  esac
  # Assets are read from the stick; confirm the motion library is staged.
  local n; n=$(find "$USB_ROOT/src/unilab/assets/motions/pi_plus/csv" -name '*.csv' 2>/dev/null | wc -l)
  msg "pi_plus motion clips staged: $n"
}

# Before unplugging. exFAT on macOS picks up resource-fork/AppleDouble files and a
# stale .DS_Store; on Linux the mount can gain a lost+found-style root entry. Park
# removes the macOS droppings and asserts no writer is active.
cmd_park() {
  local os; os="$(host_os)"
  cd "$USB_ROOT"
  if [[ -f "$USB_ROOT/.run.lock" ]]; then
    die "a detached run holds $USB_ROOT/.run.lock; collect and stop it first"
  fi
  local stop=0
  if [[ $stop -eq 0 ]] && pgrep -f "train_supermimic|train_rsl_rl|train_ufo" >/dev/null 2>&1; then
    die "training processes still running; wait for them to finish before unplugging"
  fi
  find "$USB_ROOT" -name '.DS_Store' -delete 2>/dev/null || true
  find "$USB_ROOT" -name '._*' -delete 2>/dev/null || true
  if [[ "$os" == mac ]]; then
    msg "removed macOS .DS_Store / AppleDouble files"
  fi
  sync
  msg "park: synced; safe to eject"
  if command -v diskutil >/dev/null 2>&1; then
    msg "  eject with: diskutil eject <volume>"
  else
    msg "  eject with: udisksctl unmount -b <device>  (or your desktop eject)"
  fi
}

cmd_restore() {
  local os; os="$(host_os)"
  cd "$USB_ROOT"
  if [[ "$os" == mac ]]; then
    find "$USB_ROOT" -name '.DS_Store' -delete 2>/dev/null || true
  fi
  git config core.fileMode false
  msg "restore: fileMode normalized; tree writable"
  cmd_doctor
}

case "${1:-}" in
  init) cmd_init ;;
  doctor) cmd_doctor ;;
  park) cmd_park ;;
  restore) cmd_restore ;;
  -h|--help|help|"") sed -n '2,26p' "$0" | sed 's/^# \{0,1\}//' ;;
  *) die "unknown subcommand '${1}' (try: init|doctor|park|restore)" ;;
esac
