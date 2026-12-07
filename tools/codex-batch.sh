#!/usr/bin/env bash
# Run several hand-off briefs through Codex in parallel, optionally followed
# by an independent Codex verification pass on each one.
#
# Usage:
#   tools/codex-batch.sh [options] <brief.md> [<brief.md> ...]
#
# Options:
#   --parallel <n>    Most runs at once (default: MAX_PARALLEL in agents.env).
#   --verify          After each brief's implementation run exits 0, run
#                     `codex-task.sh --review --agent $CODEX_VERIFY_AGENT` on
#                     it. The verify pass starts as soon as that brief is
#                     done; it does not wait for the other briefs.
#   --review-only     Skip implementation; only run the verification pass.
#   --effort <e>      Effort for implementation runs (overrides
#                     CODEX_EFFORT_IMPLEMENT); verify runs keep
#                     CODEX_EFFORT_VERIFY.
#   --dry-run         Show what would run; do not run Codex.
#   -h, --help        Show this help.
#
# Each brief gets its results appended by codex-task.sh. This script prints
# one summary line per brief and exits non-zero if any run failed or a
# verifier returned "VERDICT: fail".
#
# Only put briefs in one batch if their "May change" lists do not overlap
# (AGENTS.md section 6). The script checks this and refuses overlaps.

set -euo pipefail
source "$(dirname "$0")/_lib.sh"
load_agents_env

parallel="${MAX_PARALLEL:-4}"; verify=0; review_only=0; dry_run=0; effort=""
briefs=()
while [ $# -gt 0 ]; do
  case "$1" in
    --parallel) parallel="$2"; shift 2 ;;
    --verify) verify=1; shift ;;
    --review-only) review_only=1; verify=1; shift ;;
    --effort) effort="$2"; shift 2 ;;
    --dry-run) dry_run=1; shift ;;
    -h|--help) awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "$0"; exit 0 ;;
    *) [ -f "$1" ] || die "not a brief file: $1"; briefs+=("$1"); shift ;;
  esac
done
[ "${#briefs[@]}" -gt 0 ] || die "give at least one brief file (see --help)"
case "$parallel" in ''|*[!0-9]*|0) die "--parallel needs a positive integer" ;; esac

# Refuse briefs whose "May change" paths overlap: two writers, one file.
if [ "$review_only" -eq 0 ]; then
  dup="$(for b in "${briefs[@]}"; do may_change "$b"; done | sort | uniq -d)"
  [ -z "$dup" ] || die "these paths are in more than one brief's 'May change' list: $(echo $dup)"
fi

here="$(dirname "$0")"
statusdir="$(mktemp -d)"; trap 'rm -rf "$statusdir"' EXIT

# run_one <brief>: implementation (unless --review-only), then verification.
run_one() {
  local brief="$1" name code=0 vcode="-" verdict="-"
  name="$(basename "$brief" .md)"
  if [ "$review_only" -eq 0 ]; then
    local args=("$here/codex-task.sh")
    [ -n "$effort" ] && args+=(--effort "$effort")
    [ "$dry_run" -eq 1 ] && args+=(--dry-run)
    "${args[@]}" "$brief" > "$statusdir/$name.impl.out" 2>&1 || code=$?
  fi
  if [ "$verify" -eq 1 ] && [ "$code" -eq 0 ]; then
    local vargs=("$here/codex-task.sh" --review)
    [ -n "${CODEX_VERIFY_AGENT:-}" ] && vargs+=(--agent "$CODEX_VERIFY_AGENT")
    [ "$dry_run" -eq 1 ] && vargs+=(--dry-run)
    vcode=0
    "${vargs[@]}" "$brief" > "$statusdir/$name.verify.out" 2>&1 || vcode=$?
    if [ "$dry_run" -eq 1 ]; then verdict="dry-run"
    else
      verdict="$(grep -o 'VERDICT: *[a-z-]*' "$statusdir/$name.verify.out" | tail -1 | sed 's/VERDICT: *//' || true)"
      [ -n "$verdict" ] || verdict="none"
    fi
  fi
  echo "$name impl_exit=$code verify_exit=$vcode verdict=$verdict effort=$(brief_effort "$brief")" > "$statusdir/$name.status"
}

echo "codex-batch: ${#briefs[@]} brief(s), up to $parallel at once, verify=$verify, mode=${COLLAB_MODE:-split}" >&2
running=0
for b in "${briefs[@]}"; do
  run_one "$b" &
  running=$((running + 1))
  if [ "$running" -ge "$parallel" ]; then
    wait -n 2>/dev/null || wait   # bash 3.2 has no `wait -n`: fall back to a full wait
    running=$(jobs -rp | wc -l | tr -d ' ')
  fi
done
wait

fail=0
echo "----- codex-batch summary -----"
for b in "${briefs[@]}"; do
  name="$(basename "$b" .md)"
  if [ -f "$statusdir/$name.status" ]; then line="$(cat "$statusdir/$name.status")"; else line="$name status=missing"; fi
  echo "$line"
  case "$line" in *"impl_exit=0 "*) ;; *) fail=1 ;; esac
  case "$line" in *"verdict=fail"*|*"status=missing"*) fail=1 ;; esac
  case "$line" in *"verify_exit="[1-9]*) fail=1 ;; esac
  if [ "$dry_run" -eq 1 ]; then
    cat "$statusdir/$name.impl.out" 2>/dev/null | sed -n '1,3p'
  fi
done
echo "Results are appended to each brief; logs in ${HANDOFF_DIR:-.agents/handoffs}/logs/."
exit "$fail"
