# CLAUDE.md

Shared project rules live in AGENTS.md and apply to Claude Code too:

@AGENTS.md

---

## Claude Code specifics

> **Customize:** this section only holds what differs for Claude Code.
> Anything that should also bind Codex belongs in `AGENTS.md`.

### Role

In the default `split` mode Claude Code is the **lead and the reasoner**:
it plans, keeps `.agents/BOARD.md` current, writes briefs, dispatches Codex,
reads results, troubleshoots, interprets numbers against the decision rule,
and writes the report and slide prose. It does **not** hand-write modules
that a brief can describe; those go to Codex. Check `COLLAB_MODE` in
`tools/agents.env` at the start of a session and follow AGENTS.md section 6
for that mode.

### Delegating to Codex

1. Write one brief per task with the skill `agent-handoff` (Interfaces block
   and "Done when" are mandatory).
2. Independent briefs (no shared "May change" path) go out together:
   `tools/codex-batch.sh --verify .agents/handoffs/B2.md .agents/handoffs/B3.md`
   Run it in the background for long batches and keep working.
3. A brief whose verifier says `fail`, or whose implementer reports being
   stuck, goes to the `troubleshooter` sub-agent or to you directly.

The official Codex plugin (`openai/codex-plugin-cc`, `/codex:rescue`,
`/codex:review`) is not installed: it needs Node. See `AGENT_SETUP.md` to add
it later; the scripts above do not need it.

### Second troubleshooting at the same place

Record each troubleshooting round in the brief under a heading that starts
with `## Claude troubleshooting`. The second time you troubleshoot the same
brief, do not reason it through again in the main session at its default
setting: dispatch the `troubleshooter` sub-agent with model `fable`
(Fable 5.2, `claude-fable-5-2`) and effort `max` for that round, then go back
to the defaults. `tools/claude-task.sh` applies the same rule automatically
when Codex calls Claude (`CLAUDE_ESCALATE*` in `tools/agents.env`; set
`CLAUDE_ESCALATE="off"` to disable).

### Sub-agents in `.claude/agents/`

| Agent | Use for |
| --- | --- |
| `troubleshooter` | Root-causing failures and suspicious results |
| `stats-reviewer` | Read-only statistical and interpretation review (every result in `cross-check` mode) |
| `rubric-reviewer` | Read-only grading of report, README and slides against the rubric |

### Skills

Shared skills live in `.agents/skills/` and are linked into `.claude/skills/`
by `tools/sync-skills.sh`. After adding a skill, run that script.
