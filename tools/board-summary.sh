#!/usr/bin/env bash
# Print the open tasks from .agents/BOARD.md (every row whose Status is not
# "done"). Used as a Claude Code SessionStart hook so each session starts
# knowing who owns what; safe to run by hand.

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
board="$ROOT/.agents/BOARD.md"
[ -f "$board" ] || exit 0

open="$(awk -F'|' '
  /^\| *[A-Z][0-9]+/ {
    status=$5; gsub(/^ +| +$/, "", status)
    if (status != "done") print
  }' "$board")"

if [ -n "$open" ]; then
  echo "Open tasks on .agents/BOARD.md (claim before editing their files):"
  echo "| ID | Task | Owner | Status | Files it may change | Hand-off |"
  echo "$open"
else
  echo "No open tasks on .agents/BOARD.md."
fi
