#!/usr/bin/env bash
# Carry Claude Code conversation transcripts between machines via the USB stick.
#
# Transcripts are NOT stored in the project: Claude Code keeps them under
#   $CLAUDE_CONFIG_DIR/projects/<cwd-slug>/<session-id>.jsonl
# so they live on the machine that ran the conversation, not on the stick.
# This helper copies a project's transcripts (*.jsonl) plus its memory/*.md to
# the USB and restores them on another machine.
#
# Usage:
#   session_sync.sh list                 show backed-up sessions
#   session_sync.sh push [--yes]         copy this machine's transcripts to the USB
#   session_sync.sh pull [--yes]         restore transcripts from the USB
#
# Then resume with an explicit id (works from any cwd):
#   claude --resume <session-id>
#
# WARNING: a transcript records everything sent to and received from the model,
# including any credentials that were printed in the conversation. Treat the
# backup as sensitive: keep the stick private and rotate keys that appear in it.
# `push`/`pull` refuse to run without --yes for that reason.
#
# Environment overrides:
#   UNILAB_USB_ROOT   checkout root on the stick (default below)
#   CLAUDE_CONFIG_DIR default: ~/.claude
#   UNILAB_PROJECT_CWD one or more project roots whose transcripts to sync. The
#                      default covers both the checkout and its parent drive
#                      root, because a session started in either place gets a
#                      different transcript directory.

set -euo pipefail

USB_ROOT="${UNILAB_USB_ROOT:-/media/sunteng/B6BA-BC4D/UniLab}"
CLAUDE_DIR="${CLAUDE_CONFIG_DIR:-$HOME/.claude}"
PROJECT_DIRS="${UNILAB_PROJECT_CWD:-/media/sunteng/B6BA-BC4D/UniLab /media/sunteng/B6BA-BC4D}"
BACKUP_ROOT="$USB_ROOT/.claude-sessions"

slug_of() { printf '%s' "$1" | sed 's#[/.]#-#g'; }

msg() { printf '[session-sync] %s\n' "$*"; }
die() { printf '[session-sync] ERROR: %s\n' "$*" >&2; exit 1; }

require_usb() { [[ -d "$USB_ROOT" ]] || die "USB checkout not found at $USB_ROOT"; }
require_yes() {
  if [[ "${1:-}" != "--yes" ]]; then
    cat >&2 <<'EOF'
[session-sync] Refusing to copy without --yes.
  Transcripts contain the full conversation, including any API key or token
  printed in it. Only sync onto a stick you control, and rotate exposed keys.
EOF
    exit 2
  fi
}

cmd_list() {
  require_usb
  [[ -d "$BACKUP_ROOT" ]] || die "no backup at $BACKUP_ROOT (run: $0 push --yes)"
  local d f found=0
  while IFS= read -r d; do
    msg "project: ${d#"$BACKUP_ROOT"/}"
    for f in "$d"/*.jsonl; do
      [[ -f "$f" ]] || continue
      found=1
      printf '  %-40s %8s  %s\n' "$(basename "$f" .jsonl)" \
        "$(du -h "$f" | cut -f1)" "$(date -r "$f" '+%Y-%m-%d %H:%M')"
    done
  done < <(find "$BACKUP_ROOT" -mindepth 1 -maxdepth 1 -type d | sort)
  [[ $found -eq 1 ]] || msg "(no transcripts found)"
  msg "resume with: claude --resume <id>   (works from any cwd)"
}

cmd_push() {
  require_yes "${1:-}"
  require_usb
  local root slug local_dir backup_dir copied=0
  for root in $PROJECT_DIRS; do
    slug="$(slug_of "$root")"
    local_dir="$CLAUDE_DIR/projects/$slug"
    backup_dir="$BACKUP_ROOT/$slug"
    [[ -d "$local_dir" ]] || continue
    mkdir -p "$backup_dir"
    msg "copying $local_dir -> $backup_dir"
    # Transcripts are the payload. Memory files are copied when they carry
    # content; the directory itself is re-created below if it is empty so the
    # restored layout matches what Claude Code expects.
    has_payload=0
    if compgen -G "$local_dir/*.jsonl" >/dev/null; then
      rsync -rlt --chmod=Fu=rw,Fgo= --include='*.jsonl' --exclude='*' \
        "$local_dir/" "$backup_dir/"
      has_payload=1
    fi
    if [[ -n "$(find "$local_dir/memory" -name '*.md' -print -quit 2>/dev/null)" ]]; then
      rsync -rlt --chmod=Fu=rw,Fgo= --include='memory/' --include='memory/*.md' \
        --exclude='*' "$local_dir/" "$backup_dir/"
      has_payload=1
    fi
    [[ $has_payload -eq 1 ]] && copied=1
  done
  [[ $copied -eq 1 ]] || die "no transcripts found under $CLAUDE_DIR/projects for: $PROJECT_DIRS"
  cmd_list
}

cmd_pull() {
  require_yes "${1:-}"
  require_usb
  [[ -d "$BACKUP_ROOT" ]] || die "no backup at $BACKUP_ROOT"
  local d slug
  while IFS= read -r d; do
    slug="$(basename "$d")"
    mkdir -p "$CLAUDE_DIR/projects/$slug"
    msg "copying $d -> $CLAUDE_DIR/projects/$slug"
    rsync -rlt --chmod=Fu=rw,Fgo= -- "$d/" "$CLAUDE_DIR/projects/$slug/"
  done < <(find "$BACKUP_ROOT" -mindepth 1 -maxdepth 1 -type d | sort)
  cmd_list
}

case "${1:-}" in
  list) cmd_list ;;
  push) shift; cmd_push "${1:-}" ;;
  pull) shift; cmd_pull "${1:-}" ;;
  -h|--help|help|"") sed -n '2,26p' "$0" | sed 's/^# \{0,1\}//' ;;
  *) die "unknown subcommand '${1}' (try: list|push|pull)" ;;
esac
