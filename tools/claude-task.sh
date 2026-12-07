#!/usr/bin/env bash
# Hand a task from Codex (or a human) to Claude Code, non-interactively.
# Use it for what AGENTS.md section 6 assigns to Claude: troubleshooting,
# interpretation, open-ended reasoning, and prose.
#
# Usage:
#   tools/claude-task.sh [options] <brief.md | "task text">
#
# Options:
#   --review          Read-only review instead of implementation.
#   --model <m>       Override CLAUDE_MODEL for this run (opus, sonnet, ...).
#   --effort <e>      Override CLAUDE_EFFORT: low|medium|high|xhigh|max.
#   --agent <name>    Ask Claude to use a sub-agent from .claude/agents/.
#   --dry-run         Print the command and prompt; do not run Claude.
#   -h, --help        Show this help.
#
# The second time Claude troubleshoots the same brief, that run uses
# CLAUDE_ESCALATE_MODEL at CLAUDE_ESCALATE_EFFORT (tools/agents.env).
#
# Note for Codex: Claude Code needs network access and writes its session
# files under ~/.claude, so inside the Codex sandbox this command must be run
# with escalated permissions (Codex will ask for approval).

set -euo pipefail
source "$(dirname "$0")/_lib.sh"
load_agents_env

mode="implement"; model="${CLAUDE_MODEL:-}"; effort="${CLAUDE_EFFORT:-}"
agent=""; dry_run=0; task=""; pinned=0

while [ $# -gt 0 ]; do
  case "$1" in
    --review) mode="review"; shift ;;
    --model) model="$2"; pinned=1; shift 2 ;;
    --effort) effort="$2"; pinned=1; shift 2 ;;
    --agent) agent="$2"; shift 2 ;;
    --dry-run) dry_run=1; shift ;;
    -h|--help) awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "$0"; exit 0 ;;
    *) task="$1"; shift ;;
  esac
done
[ -n "$task" ] || die "give a brief file or task text (see --help)"

claude_bin="$(find_claude)" || die "claude not found; set CLAUDE_BIN in tools/agents.env"

brief="$(make_brief "$task")"

# Second troubleshooting run at the same place: think with the strongest
# setting for this run only.
escalated=""
if [ "$mode" = "implement" ] && [ -f "$task" ] && [ "$pinned" -eq 0 ] \
   && [ "${CLAUDE_ESCALATE:-on}" = "on" ]; then
  attempt=$(( $(claude_attempts "$brief") + 1 ))
  if [ "$attempt" -ge "${CLAUDE_ESCALATE_AT:-2}" ]; then
    model="${CLAUDE_ESCALATE_MODEL:-claude-fable-5-2}"
    effort="${CLAUDE_ESCALATE_EFFORT:-max}"
    escalated="attempt $attempt on this brief: escalated to $model, effort $effort"
    echo "note: $escalated" >&2
  fi
fi
logdir="$ROOT/${HANDOFF_DIR:-.agents/handoffs}/logs"; mkdir -p "$logdir"
stamp="$(timestamp)"; base="$(basename "$brief" .md)"
log="$logdir/$base-claude-$mode-$stamp.log"
msg="$logdir/$base-claude-$mode-$stamp.last.md"

if [ "$mode" = "review" ]; then
  tools="${CLAUDE_REVIEW_TOOLS:-Read,Glob,Grep}"; perm="default"
  role="You are the REVIEWER. Do not modify any file. Check the work described in the brief against its 'Done when' list and the 'Review checklist' in .agents/skills/tgml-methods/SKILL.md. Report findings as file:line, problem, consequence, smallest fix, most serious first."
else
  tools="${CLAUDE_TASK_TOOLS:-Read,Glob,Grep,Edit,Write}"; perm="${CLAUDE_PERMISSION_MODE:-acceptEdits}"
  role="You are the TROUBLESHOOTER and REASONER. Diagnose before you change anything: state the root cause with evidence (file:line, command output), then make the smallest fix the brief allows, run it, and read the output before reporting success. Do not commit."
fi
[ -n "$agent" ] && role="$role Delegate the work to your sub-agent '$agent' defined in .claude/agents/."

prompt="You are Claude Code, working with Codex in this project (collaboration mode: ${COLLAB_MODE:-split}).
Follow AGENTS.md and the skill .agents/skills/agent-handoff/SKILL.md.
$role
Do not edit the brief file itself; your final message will be appended to it.
End with a concise result: files changed, commands run with key output, open questions.

Brief file: ${brief#$ROOT/}
----- BRIEF START -----
$(cat "$brief")
----- BRIEF END -----"

cmd=("$claude_bin" -p --output-format text --permission-mode "$perm" --allowedTools "$tools")
[ "$mode" = "review" ] && cmd+=(--disallowedTools "Edit,Write,NotebookEdit")
[ -n "$model" ] && cmd+=(--model "$model")
[ -n "$effort" ] && cmd+=(--effort "$effort")

if [ "$dry_run" -eq 1 ]; then
  printf 'command:'; printf ' %q' "${cmd[@]}"; echo " < prompt"
  echo "brief:   ${brief#$ROOT/}"
  echo "log:     ${log#$ROOT/}"
  echo "----- prompt -----"; echo "$prompt"
  [ -f "$task" ] || rm -f "$brief"   # dry run leaves no ad-hoc brief behind
  exit 0
fi

echo "claude ($mode, model=${model:-default}, effort=${effort:-default}) on ${brief#$ROOT/} ..." >&2
set +e
(cd "$ROOT" && printf '%s\n' "$prompt" | "${cmd[@]}") > "$msg" 2> "$log"
code=$?
set -e
cat "$msg" >> "$log"

append_result "$brief" "claude" "$mode" "$msg" "$log" "$code"
[ -n "$escalated" ] && echo "_Claude escalation: ${escalated}._" >> "$brief"
echo "done (exit $code). Result appended to ${brief#$ROOT/}" >&2
[ -s "$msg" ] && cat "$msg"
exit "$code"
