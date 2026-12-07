#!/usr/bin/env bash
# Make every shared skill in .agents/skills/ visible to Claude Code.
#
# Codex reads skills from .agents/skills/ directly. Claude Code reads them
# from .claude/skills/. This script links each shared skill into
# .claude/skills/<name> and removes links whose target no longer exists.
#
# Usage:
#   tools/sync-skills.sh          # symlinks (default; macOS / Linux)
#   tools/sync-skills.sh --copy   # real copies (e.g. for Windows teammates)
#
# Customize: Claude-only skills can live as real folders in .claude/skills/;
# this script never touches folders that are not symlinks.

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
src="$ROOT/.agents/skills"; dst="$ROOT/.claude/skills"
copy=0; [ "${1:-}" = "--copy" ] && copy=1
mkdir -p "$dst"

# Remove dangling links left by deleted or renamed skills.
for link in "$dst"/*; do
  [ -L "$link" ] && [ ! -e "$link" ] && { rm "$link"; echo "removed stale link $(basename "$link")"; }
done

for dir in "$src"/*/; do
  [ -f "$dir/SKILL.md" ] || continue
  name="$(basename "$dir")"; target="$dst/$name"
  if [ -e "$target" ] && [ ! -L "$target" ] && [ "$copy" -eq 0 ]; then
    echo "skip $name: .claude/skills/$name is a real folder (Claude-only skill?)"
    continue
  fi
  rm -rf "$target"
  if [ "$copy" -eq 1 ]; then
    cp -R "$dir" "$target"; echo "copied $name"
  else
    ln -s "../../.agents/skills/$name" "$target"; echo "linked $name"
  fi
done
