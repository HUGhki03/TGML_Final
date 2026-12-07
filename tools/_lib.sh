#!/usr/bin/env bash
# Shared helpers for tools/codex-task.sh, tools/codex-batch.sh and
# tools/claude-task.sh.
# Bash 3.2 compatible (macOS default shell). Not meant to be run directly.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Load tools/agents.env without letting it override values already exported
# in the environment (so `CODEX_MODEL=x tools/codex-task.sh ...` wins).
load_agents_env() {
  local file="$ROOT/tools/agents.env" line key value
  [ -f "$file" ] || return 0
  while IFS= read -r line || [ -n "$line" ]; do
    case "$line" in ''|'#'*) continue ;; esac
    key="${line%%=*}"
    value="${line#*=}"
    case "$value" in
      \"*) value="${value#\"}"; value="${value%%\"*}" ;;   # "quoted"  # comment
      *)   value="${value%%#*}"; value="${value%"${value##*[! ]}"}" ;;  # bare # comment
    esac
    if [ -z "${!key+x}" ]; then
      export "$key=$value"
    fi
  done < "$file"
}

die() { echo "error: $*" >&2; exit 1; }

# export_project_caches: point tool caches at .cache/ inside the project, so
# they are writable inside the Codex workspace-write sandbox.
export_project_caches() {
  mkdir -p "$ROOT/.cache/matplotlib" "$ROOT/.cache/xdg" "$ROOT/.cache/numba"
  export MPLCONFIGDIR="${MPLCONFIGDIR:-$ROOT/.cache/matplotlib}"
  export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ROOT/.cache/xdg}"
  export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-$ROOT/.cache/numba}"
  export PYTHONDONTWRITEBYTECODE=1
  # macOS may hide the editable-install .pth file; Python then skips it.
  export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
}

# may_change <brief>: the brief's "- May change:" paths, one per line.
may_change() {
  sed -n 's/^- May change: *//p' "$1" | tr ',' '\n' | sed 's/[` ]//g' | grep -v '^$' || true
}

# source_fingerprint [path...]: one "sha  path" line per file under the given
# paths (default: every source, config, test and instruction file). Used to
# prove a verifier changed none of the files it reviewed.
source_fingerprint() {
  local paths=("$@")
  if [ "${#paths[@]}" -eq 0 ]; then
    paths=(src experiments scripts tests configs tools report slides .codex .claude
           .agents/skills AGENTS.md CLAUDE.md AGENT_SETUP.md README.md run_all.sh
           pyproject.toml requirements.txt)
  fi
  (cd "$ROOT" && find "${paths[@]}" -type f -not -path '*/__pycache__/*' 2>/dev/null \
     | sort | xargs shasum 2>/dev/null) || true
}

# find_codex: print the codex binary ($CODEX_BIN, $PATH, then ChatGPT.app).
find_codex() {
  local c="${CODEX_BIN:-}"
  if [ -z "$c" ]; then
    if command -v codex >/dev/null 2>&1; then c="$(command -v codex)"
    elif [ -x "/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex" ]; then
      c="/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex"
    elif [ -x "/Applications/Codex.app/Contents/Resources/codex" ]; then
      c="/Applications/Codex.app/Contents/Resources/codex"
    fi
  fi
  [ -n "$c" ] && [ -x "$c" ] || return 1
  echo "$c"
}

# find_claude: print the claude binary ($CLAUDE_BIN, $PATH, newest VS Code extension).
find_claude() {
  local c="${CLAUDE_BIN:-}"
  if [ -z "$c" ]; then
    if command -v claude >/dev/null 2>&1; then c="$(command -v claude)"
    else
      c="$(ls -d "$HOME"/.vscode/extensions/anthropic.claude-code-*/resources/native-binary/claude 2>/dev/null \
        | sort -V | tail -1 || true)"
    fi
  fi
  [ -n "$c" ] && [ -x "$c" ] || return 1
  echo "$c"
}

timestamp() { date +"%Y%m%d-%H%M%S"; }

# make_brief <text-or-path>: prints the path of a brief file. If the argument
# is an existing file it is used as is; otherwise a new ad-hoc brief is
# created from the text.
make_brief() {
  local arg="$1" dir="$ROOT/${HANDOFF_DIR:-.agents/handoffs}" path
  if [ -f "$arg" ]; then
    (cd "$(dirname "$arg")" && echo "$(pwd)/$(basename "$arg")")
    return
  fi
  mkdir -p "$dir"
  # $$ keeps ad-hoc briefs unique when several are created in the same second.
  path="$dir/adhoc-$(timestamp)-$$.md"
  {
    echo "# Ad-hoc task"
    echo
    echo "## Goal"
    echo "$arg"
    echo
    echo "## Scope"
    echo "- May change: whatever the goal requires inside this project; nothing in docs/course/."
  } > "$path"
  echo "$path"
}

# append_result <brief> <agent> <mode> <message-file> <log-file> <exit-code>
append_result() {
  local brief="$1" agent="$2" mode="$3" msg="$4" log="$5" code="$6"
  {
    echo
    echo "## Result — $agent ($mode), $(date '+%Y-%m-%d %H:%M'), exit $code"
    echo
    if [ -s "$msg" ]; then cat "$msg"; else echo "_No final message captured. See the log._"; fi
    echo
    echo "_Full log: ${log#$ROOT/}_"
  } >> "$brief"
}

# --- Effort ladder and auto-escalation -------------------------------------
EFFORT_LADDER="low medium high xhigh max ultra"

# effort_rank <level>: position on EFFORT_LADDER (0 = low), or -1 if unknown.
effort_rank() {
  local i=0 level
  for level in $EFFORT_LADDER; do
    if [ "$level" = "$1" ]; then echo "$i"; return; fi
    i=$((i + 1))
  done
  echo -1
}

# brief_effort <brief>: the value of the brief's first "Effort:" line, or empty.
brief_effort() {
  sed -n 's/^[-* ]*\**[Ee]ffort:\** *\([a-z]*\).*/\1/p' "$1" | head -1
}

# escalate_effort <brief> <reason>: Codex got this brief wrong once, so raise
# its "Effort:" line one level, up to CODEX_ESCALATE_MAX (off when
# CODEX_AUTO_ESCALATE is not "on"). Notes the change at the end of the brief.
escalate_effort() {
  local brief="$1" reason="$2" cap="${CODEX_ESCALATE_MAX:-xhigh}"
  local cur had=1 r c lvl tmp
  [ "${CODEX_AUTO_ESCALATE:-on}" = "on" ] || return 0
  cur="$(brief_effort "$brief")"
  if [ -z "$cur" ]; then cur="${CODEX_EFFORT_IMPLEMENT:-high}"; had=0; fi
  r="$(effort_rank "$cur")"; c="$(effort_rank "$cap")"
  if [ "$r" -lt 0 ] || [ "$c" -lt 0 ] || [ "$r" -ge "$c" ]; then
    printf '\n_Auto-escalation: %s; effort stays at %s (cap %s)._\n' "$reason" "$cur" "$cap" >> "$brief"
    echo "auto-escalation: ${brief##*/} stays at $cur (cap $cap)" >&2
    return 0
  fi
  lvl="$(set -- $EFFORT_LADDER; shift $((r + 1)); echo "$1")"
  tmp="$brief.escalate.$$"
  awk -v lvl="$lvl" -v had="$had" '
    had == 1 && !done && /^[-* ]*\**[Ee]ffort:/ { print "Effort: " lvl; done = 1; next }
    { print }
    had == 0 && NR == 1 { print ""; print "Effort: " lvl }
  ' "$brief" > "$tmp" && mv "$tmp" "$brief"
  printf '\n_Auto-escalation: %s; Effort raised from %s to %s for the next attempt._\n' "$reason" "$cur" "$lvl" >> "$brief"
  echo "auto-escalation: ${brief##*/} effort $cur -> $lvl" >&2
}

# claude_attempts <brief>: how many times Claude has already troubleshot this
# brief (script runs and in-session "## Claude troubleshooting" sections).
claude_attempts() {
  grep -cE '^## (Result — claude \(implement\)|Claude troubleshooting)' "$1" || true
}
