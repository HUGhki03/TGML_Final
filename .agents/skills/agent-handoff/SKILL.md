---
name: agent-handoff
description: Coordinate work between Claude Code and Codex in this project — claim tasks on the shared board, write a hand-off brief with an Interfaces block, dispatch briefs to Codex in parallel with verification (tools/codex-batch.sh), hand troubleshooting to Claude (tools/claude-task.sh), and review results. Use when splitting work across agents, delegating a scoped task, or asking the other agent for a review.
---

# Agent hand-off protocol

Two agent systems share this folder. Who does what is set by the human in
`AGENTS.md` section 6 and by `COLLAB_MODE` in `tools/agents.env`. In the
default `split` mode: Claude plans, troubleshoots, interprets and writes
prose; Codex implements well-scoped tasks in parallel and verifies.

> **Customize:** change the brief template, the review rule, or the batch
> procedure here. Script defaults (binaries, models, effort, parallel cap,
> sandbox) are in `tools/agents.env`.

## 1. Claim the task on the board

Edit `.agents/BOARD.md` before starting. One row per task:

```
| ID | Task | Owner | Status | Files it may change | Hand-off |
| B3 | Readouts and decoders | codex | in-progress | src/tgml/readouts.py, src/tgml/decoders.py, tests/test_readouts.py | .agents/handoffs/B3.md |
```

- **Owner:** `claude`, `codex`, or `human`.
- **Status:** `todo` → `in-progress` → `verify` → `done` (or `blocked`).
- Never edit a file listed under an open task you do not own.

## 2. Write the brief

Create `.agents/handoffs/<ID>.md`. The receiving agent starts with no memory
of your conversation, so the brief is all it knows. Keep a task to one
module, one script, or one figure.

```markdown
# <ID>: <one-line task>

Effort: high

## Goal
What must exist when this is done, and why it matters for the report.

## Context
- Read first: AGENTS.md, .agents/skills/tgml-methods/SKILL.md, <paths>.
- Decisions already made (do not reopen them).
- What has been tried or ruled out.

## Interfaces
- Consumes: exact signatures from earlier tasks.
- Produces: exact names, parameters, return types later tasks rely on.

## Scope
- May change: <comma-separated paths>
- Must not change: <paths>

## Done when
- [ ] Concrete, checkable commands with the expected output, e.g.
      `.venv/bin/pytest tests/test_readouts.py -q` → all pass.

## Result (filled in by the receiver)
```

The `- May change:` line must be a single comma-separated line:
`tools/codex-batch.sh` reads it to refuse overlapping parallel briefs.

The optional `Effort:` line sets the reasoning effort for this brief's
implementation run (`low | medium | high | xhigh | max | ultra`). Precedence:
`--effort` flag > the brief's `Effort:` line > `CODEX_EFFORT_IMPLEMENT` in
`tools/agents.env`. Verification runs always use `CODEX_EFFORT_VERIFY`.
Rule of thumb: `medium` for mechanical edits, `high` for a module with
tests, `xhigh` for numerics where a subtle bug changes a conclusion.

**Auto-escalation.** Each time a verifier returns `VERDICT: fail` on a brief,
`tools/codex-task.sh` raises that brief's `Effort:` line one level
(`low > medium > high > xhigh > max > ultra`, capped at `CODEX_ESCALATE_MAX`)
and notes it at the end of the brief; the batch summary shows the new
`effort=`. Turn it off with `CODEX_AUTO_ESCALATE="off"` in `tools/agents.env`.
A fix brief for a failed task (`B3f` for `B3`) starts at the failed brief's
current `Effort:` (already raised), never lower. A verifier that breaks the
integrity rule does not escalate the task: that failure is the verifier's.

**Claude escalation.** Claude records each troubleshooting round in the brief
under `## Claude troubleshooting …`. The second round on the same brief runs
on Fable 5.2 at effort `max` (in-session: the `troubleshooter` sub-agent with
that model; via `tools/claude-task.sh`: automatic, `CLAUDE_ESCALATE*` in
`tools/agents.env`), for that round only.

## 3. Dispatch

Claude → Codex, several independent briefs at once, each verified by a
separate Codex run as soon as it finishes:

```bash
tools/codex-batch.sh --verify .agents/handoffs/B2.md .agents/handoffs/B3.md .agents/handoffs/B4.md
```

One brief: `tools/codex-task.sh <brief>`; review only:
`tools/codex-task.sh --review --agent verifier <brief>`.

Codex → Claude (troubleshooting, interpretation; needs escalated
permissions inside the Codex sandbox):

```bash
tools/claude-task.sh .agents/handoffs/B3-debug.md
tools/claude-task.sh --review --agent stats-reviewer .agents/handoffs/B6.md
```

Each script appends the receiver's final message to the brief under
`## Result — ...` and saves the full log in `.agents/handoffs/logs/`.
Long batches: run in the background and keep working on non-overlapping
tasks.

## 4. After the batch

| Outcome | Next step |
| --- | --- |
| `impl_exit=0`, `verdict=pass` | Board → `done`. In `cross-check` mode, also run Claude's `stats-reviewer`. |
| `verdict=pass-with-notes` | Claude reads the notes; fixes go into a follow-up brief or are accepted with a reason on the board. |
| `verdict=fail`, or implementer reports stuck | Claude troubleshoots (directly or with the `troubleshooter` sub-agent): root cause first, then the smallest fix or a new brief. |
| `impl_exit≠0` | Read the log; usually a tooling problem (sandbox, path, network). Fix and re-run that brief alone. |

## Rules

- No number reaches the report until a verifier other than its implementer
  has passed it.
- Do not delegate tasks that need the human's judgement (a frozen value, the
  headline claim, scope cuts). Ask the human.
- Do not commit; leave changes uncommitted for review.
