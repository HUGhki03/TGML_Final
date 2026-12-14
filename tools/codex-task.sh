#!/usr/bin/env bash
# Delegate one task from Claude Code (or a human) to Codex, non-interactively.
#
# Usage:
#   tools/codex-task.sh [options] <brief.md | "task text">
#
# Options:
#   --review          Read-only review instead of implementation.
#   --app             Run through the Codex app-server so the conversation
#                     appears in the Codex app (default: CODEX_TRANSPORT).
#   --local           Run as a separate `codex exec` process (model/effort/
#                     sandbox options apply).
#   --model <m>       Override CODEX_MODEL (local runs only).
#   --effort <e>      Effort for this run: low|medium|high|xhigh|max|ultra,
#                     or persistent (GPT-6.3-Astra only: keeps working on a
#                     long task; never reached by auto-escalation).
#                     If omitted: the brief's "Effort:" line (implementation
#                     runs), then CODEX_EFFORT_IMPLEMENT, or
#                     CODEX_EFFORT_VERIFY with --review. Local runs only.
#   --agent <name>    Ask Codex to use a sub-agent from .codex/agents/.
#   --trust           Also mark this project as trusted in your user Codex
#                     config, so .codex/config.toml and .codex/agents/ load.
#                     Needed once; writes to ~/.codex; forces a local run.
#   --dry-run         Print the command and prompt; do not run Codex.
#   -h, --help        Show this help.
#
# The brief follows .agents/skills/agent-handoff/SKILL.md. Codex's final
# message is appended to the brief under "## Result"; the full event log goes
# to <HANDOFF_DIR>/logs/. Defaults come from tools/agents.env.
# When a --review run on a brief file ends in "VERDICT: fail", the brief's
# "Effort:" line is raised one level (CODEX_AUTO_ESCALATE, CODEX_ESCALATE_MAX).

set -euo pipefail
source "$(dirname "$0")/_lib.sh"
load_agents_env

mode="implement"; model="${CODEX_MODEL:-}"; effort=""
agent=""; dry_run=0; trust=0; task=""; transport=""; tuned=0

while [ $# -gt 0 ]; do
  case "$1" in
    --review) mode="review"; shift ;;
    --app) transport="app"; shift ;;
    --local) transport="local"; shift ;;
    --model) model="$2"; tuned=1; shift 2 ;;
    --effort) effort="$2"; tuned=1; shift 2 ;;
    --agent) agent="$2"; shift 2 ;;
    --dry-run) dry_run=1; shift ;;
    --trust) trust=1; shift ;;
    -h|--help) awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "$0"; exit 0 ;;
    *) task="$1"; shift ;;
  esac
done
[ -n "$task" ] || die "give a brief file or task text (see --help)"

codex_bin="$(find_codex)" || die "codex not found; set CODEX_BIN in tools/agents.env"
brief="$(make_brief "$task")"

# Effort: --effort flag > the brief's "Effort:" line (implementation runs
# only; it describes the implementation) > tools/agents.env.
effort_from="--effort"
if [ -z "$effort" ] && [ "$mode" = "implement" ]; then
  effort="$(sed -n 's/^[-* ]*\**[Ee]ffort:\** *\([a-z]*\).*/\1/p' "$brief" | head -1)"
  effort_from="brief"
fi
if [ -z "$effort" ]; then
  if [ "$mode" = "review" ]; then effort="${CODEX_EFFORT_VERIFY:-}"
  else effort="${CODEX_EFFORT_IMPLEMENT:-}"; fi
  effort_from="agents.env"
fi
case "$effort" in
  ''|low|medium|high|xhigh|max|ultra|persistent) ;;
  *) die "unknown effort '$effort' (use low|medium|high|xhigh|max|ultra|persistent)" ;;
esac

# Pick the transport: flag > agents.env (per mode) > local.
if [ -z "$transport" ]; then
  if [ "$mode" = "review" ]; then transport="${CODEX_REVIEW_TRANSPORT:-local}"
  else transport="${CODEX_TRANSPORT:-local}"; fi
fi
if [ "$transport" = "app" ] && [ "$trust" -eq 1 ]; then
  echo "note: --trust needs a local run; using --local for this run." >&2
  transport="local"
fi
if [ "$transport" = "app" ] && [ "$dry_run" -eq 0 ]; then
  if ! "$codex_bin" app-server daemon version 2>/dev/null | grep -q '"status":"running"'; then
    echo "note: the Codex app-server daemon is not running; using a local run." >&2
    transport="local"
  fi
fi
if [ "$transport" = "app" ] && [ "$tuned" -eq 1 ]; then
  echo "note: --model/--effort are ignored in app runs; the app-server's config decides." >&2
fi

logdir="$ROOT/${HANDOFF_DIR:-.agents/handoffs}/logs"; mkdir -p "$logdir"
stamp="$(timestamp)"; base="$(basename "$brief" .md)"
log="$logdir/$base-codex-$mode-$stamp.jsonl"
msg="$logdir/$base-codex-$mode-$stamp.last.md"

if [ "$mode" = "review" ]; then
  sandbox="${CODEX_REVIEW_SANDBOX:-workspace-write}"
  role="You are the VERIFIER. Do not modify any source, config or test file (the script fingerprints them before and after your run; any change fails the verification). Re-running scripts that write under results/, figures/ or .cache/ is fine. Re-run the commands in the brief's 'Done when' list yourself and check each item, then apply the 'Review checklist' in .agents/skills/tgml-methods/SKILL.md to the files the brief names. Report findings as file:line, problem, consequence, smallest fix, most serious first. Write your report in English. End with one line: VERDICT: pass | pass-with-notes | fail."
else
  sandbox="${CODEX_SANDBOX:-workspace-write}"
  role="You are the IMPLEMENTER. Change only the files the brief allows. Write the tests first, run what you write with .venv/bin/python or .venv/bin/pytest, and read the output before reporting success. Do not commit. If you are stuck on something that needs judgement rather than execution, stop and describe the problem precisely instead of guessing: Claude Code will troubleshoot it. Write your final message in English."
fi
[ -n "$agent" ] && role="$role Delegate the work to your custom sub-agent '$agent' defined in .codex/agents/."

# The first line becomes the conversation title in the Codex app.
title="$(sed -n 's/^# //p' "$brief" | head -1)"
[ -n "$title" ] || title="$base"
label="implement"; [ "$mode" = "review" ] && label="verify"

prompt="[Claude -> Codex | $label] $title
You are Codex, working with Claude Code in this project (collaboration mode: ${COLLAB_MODE:-split}).
Follow AGENTS.md and the skill .agents/skills/agent-handoff/SKILL.md.
$role
Do not edit the brief file itself; your final message will be appended to it.
End with a concise result: files changed, commands run with key output, open questions.

Brief file: ${brief#$ROOT/}
----- BRIEF START -----
$(cat "$brief")
----- BRIEF END -----"

if [ "$transport" = "app" ]; then
  # --remote accepts only the prompt and output options; the working
  # directory is taken from where the command runs, hence the `cd` below.
  cmd=("$codex_bin" exec --remote unix:// --json -o "$msg")
  where="app, config from Codex"
else
  cmd=("$codex_bin" exec -C "$ROOT" -s "$sandbox" --skip-git-repo-check --json -o "$msg")
  [ -n "$model" ] && cmd+=(-m "$model")
  [ -n "$effort" ] && cmd+=(-c "model_reasoning_effort=\"$effort\"")
  [ "$trust" -eq 1 ] && cmd+=(--trust)
  where="local, sandbox=$sandbox, effort=${effort:-config}${effort:+ from $effort_from}"
fi

if [ "$dry_run" -eq 1 ]; then
  printf 'command:'; printf ' %q' "${cmd[@]}" -; echo
  echo "run in:  $ROOT ($where)"
  echo "brief:   ${brief#$ROOT/}"
  echo "log:     ${log#$ROOT/}"
  echo "----- prompt -----"; echo "$prompt"
  [ -f "$task" ] || rm -f "$brief"   # dry run leaves no ad-hoc brief behind
  exit 0
fi

# Tools such as matplotlib need writable cache folders. Keep them inside the
# project (git-ignored) so they work in the workspace-write sandbox.
export_project_caches

# Reviews that run with write access are checked afterwards, in two ways
# that stay correct while other agents edit other files in parallel:
#  1. the files this brief owns ("May change") must be byte-identical
#     before and after the verification (catches edits through the shell);
#  2. Codex's event log must contain no file_change item (catches patches
#     to any file).
before=""; owned=(); integrity_failed=0
if [ "$mode" = "review" ] && [ "$sandbox" != "read-only" ]; then
  while IFS= read -r p; do [ -n "$p" ] && owned+=("$p"); done < <(may_change "$brief")
  if [ "${#owned[@]}" -gt 0 ]; then before="$(source_fingerprint "${owned[@]}")"; else before="none"; fi
fi

echo "codex ($mode, $where) on ${brief#$ROOT/} ..." >&2
set +e
(cd "$ROOT" && printf '%s\n' "$prompt" | "${cmd[@]}" -) > "$log" 2>&1
code=$?
set -e

append_result "$brief" "codex" "$mode" "$msg" "$log" "$code"
if [ -n "$before" ]; then
  changed=""
  if [ "${#owned[@]}" -gt 0 ]; then
    changed="$(diff <(echo "$before") <(source_fingerprint "${owned[@]}") | sed -n 's/^[<>] [0-9a-f]* *//p' | sort -u || true)"
  fi
  patched="$(grep '"type":"file_change"' "$log" | grep -o '"path":"[^"]*"' | cut -d'"' -f4 | sed "s#^$ROOT/##" | sort -u || true)"
  changed="$(printf '%s\n%s\n' "$changed" "$patched" | grep -v '^$' | sort -u || true)"
  if [ -n "$changed" ]; then
    { echo; echo "**Integrity check failed: the verifier changed source files:** $(echo $changed). VERDICT: fail"; } >> "$brief"
    echo "error: the verifier changed source files: $(echo $changed)" >&2
    [ "$code" -eq 0 ] && code=3
    integrity_failed=1
  fi
fi
# A failed verification means Codex got the task wrong: think harder next
# time. A verifier that broke the integrity rule is the verifier's fault, not
# the task's, so that case does not escalate.
if [ "$mode" = "review" ] && [ -f "$task" ] && [ "$integrity_failed" -eq 0 ]; then
  verdict="$(grep -o 'VERDICT: *[a-z-]*' "$msg" 2>/dev/null | tail -1 | sed 's/VERDICT: *//' || true)"
  if [ "$verdict" = "fail" ]; then escalate_effort "$brief" "verifier returned VERDICT: fail"; fi
fi
thread="$(grep -o '"thread_id":"[^"]*"' "$log" | head -1 | cut -d'"' -f4 || true)"
if [ -n "$thread" ]; then
  if [ "$transport" = "app" ]; then
    echo "_Codex conversation: \"[Claude -> Codex | $label] $title\" in the Codex app (project TGML_Final), thread ${thread}_" >> "$brief"
  else
    echo "_Codex conversation (not listed in the app): codex resume ${thread}_" >> "$brief"
  fi
fi
echo "done (exit $code). Result appended to ${brief#$ROOT/}" >&2
[ -n "$thread" ] && echo "thread: $thread ($transport)" >&2
[ -s "$msg" ] && cat "$msg"
exit "$code"
