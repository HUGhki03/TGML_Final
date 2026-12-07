# Agent setup: Claude Code + Codex

How the two agent systems in this folder are wired together, what was set up
once, and which file to edit for each kind of change. Adapted from the setup
in `~/Desktop/NDA_Final`, with Python instead of R, a parallel batch runner,
and switchable collaboration modes.

## How it fits together

```
                 AGENTS.md  (shared rules + division of labor; Codex reads it,
                     |       CLAUDE.md imports it)
      +--------------+----------------+
      |                               |
  Claude Code (lead, reasoner)    Codex (parallel implementer + verifier)
  CLAUDE.md                       .codex/config.toml
  .claude/agents/*.md             .codex/agents/*.toml
  .claude/skills/ --symlinks-->   .agents/skills/   <-- Codex reads directly
      |                               |
      +---- .agents/BOARD.md ---------+   task board: who owns which files
      +---- .agents/handoffs/ --------+   briefs + appended results + logs/
      |                               |
  tools/codex-batch.sh --verify --> N x `codex exec` (implement), each then
                                    `codex exec --sandbox read-only` (verify)
  tools/codex-task.sh  ----------> one `codex exec`            (Claude -> Codex)
  claude -p  <-------------------- tools/claude-task.sh        (Codex -> Claude)
                     |
              tools/agents.env   <-- ONE file for mode and intensity
```

## Division of labor and modes

The human's rule (AGENTS.md section 6): parallel work with a clear goal,
command execution and verification go to Codex as multiple agents; fuzzy
reasoning, open-ended thinking and troubleshooting go to Claude Code.

`COLLAB_MODE` in `tools/agents.env` switches between `split` (default),
`cross-check`, `codex-leads` and `claude-solo`; the table in AGENTS.md
section 6 says what each one changes.

## File map

| File | Read by | Purpose |
| --- | --- | --- |
| `AGENTS.md` | both | Project, data, layout, Python conventions, analysis rules, division of labor, modes, safety |
| `CLAUDE.md` | Claude | Imports `AGENTS.md`; Claude's role and delegation routine |
| `tools/agents.env` | scripts | **Mode and intensity**: `COLLAB_MODE`, effort per role, `MAX_PARALLEL`, models, sandbox, transport |
| `.codex/config.toml` | Codex | Defaults for sessions you open yourself: effort, sandbox, network, sub-agent concurrency |
| `.codex/agents/*.toml` | Codex | Sub-agents: `implementer`, `verifier`, `stats_reviewer` |
| `.claude/agents/*.md` | Claude | Sub-agents: `troubleshooter`, `stats-reviewer`, `rubric-reviewer` (each pins `model` and `effort`) |
| `.agents/skills/*/SKILL.md` | both | `agent-handoff`, `tgml-methods`, `nwb-data`, `report-rubric`, `scientific-critical-thinking` |
| `.claude/skills/` | Claude | Symlinks to the shared skills (`tools/sync-skills.sh`) |
| `.claude/settings.json` | Claude | Permissions (venv, tools scripts), SessionStart hook that prints the board |
| `.agents/BOARD.md` | both | Task board |
| `.agents/handoffs/` | both | One brief per task; results appended; logs in `logs/` (git-ignored) |
| `tools/codex-batch.sh` | Claude, you | Many briefs → Codex in parallel, optional verify pass per brief |
| `tools/codex-task.sh` | Claude, you | One brief → Codex (`--review` for read-only verification) |
| `tools/claude-task.sh` | Codex, you | One brief → Claude Code (troubleshooting, interpretation) |
| `tools/sync-skills.sh` | you | Re-link skills after adding one |
| `tools/board-summary.sh` | Claude hook | Prints open tasks at session start |
| `tools/templates/claude-settings.json` | — | Copy of `.claude/settings.json` to restore from |

## One-time setup (done on 2026-12-06)

1. Python 3.12 environment: `python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .`
2. Data: `data/raw/Mouse32-140822.nwb` (sha256-checked); a fresh clone runs
   `.venv/bin/python scripts/download_data.py`.
3. Codex trusts this folder (one entry in `~/.codex/config.toml`, made by
   `tools/codex-task.sh --trust ...`), so `.codex/config.toml` and
   `.codex/agents/` load.
4. `.claude/settings.json` copied from the template.

Optional, not installed: the official Codex plugin for Claude Code
(`openai/codex-plugin-cc`; `/codex:rescue`, `/codex:review`). It needs Node
≥ 18.18 (`brew install node`) and `codex` on `PATH`
(`export PATH="/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin:$PATH"`).
Then add to `.claude/settings.json`:
`"extraKnownMarketplaces": {"openai-codex": {"source": {"source": "github", "repo": "openai/codex-plugin-cc"}}}, "enabledPlugins": {"codex@openai-codex": true}`.

## Everyday use

```bash
# Claude (or you) sends independent briefs to Codex in parallel, each verified
tools/codex-batch.sh --verify .agents/handoffs/B2.md .agents/handoffs/B3.md .agents/handoffs/B4.md

# One brief; then an independent read-only verification
tools/codex-task.sh .agents/handoffs/B6.md
tools/codex-task.sh --review --agent verifier .agents/handoffs/B6.md

# Codex (or you) hands a problem to Claude Code
tools/claude-task.sh .agents/handoffs/B6-debug.md
tools/claude-task.sh --review --agent stats-reviewer .agents/handoffs/B6.md

# Preview exactly what would run
tools/codex-batch.sh --dry-run --verify .agents/handoffs/B2.md .agents/handoffs/B3.md
```

**Watching runs in the Codex app.** Set `CODEX_TRANSPORT="app"` in
`tools/agents.env` and every implementation run appears in the Codex app under
this project as `[Claude -> Codex | implement] <brief title>`. In app runs the
app-server's own config picks effort, so per-run effort settings are ignored;
the default is therefore `local`. Local runs can be reopened with
`codex resume <thread>` (the thread id is written at the end of the brief).

## Customizing

| To change … | Edit |
| --- | --- |
| Collaboration mode | `tools/agents.env` → `COLLAB_MODE` |
| Codex effort (implement / verify), parallel cap, model | `tools/agents.env` → `CODEX_EFFORT_IMPLEMENT`, `CODEX_EFFORT_VERIFY`, `MAX_PARALLEL`, `CODEX_MODEL` |
| Effort for one task | `Effort:` line in its brief, or `--effort` on the command |
| Raise a task's effort one level after each failed verification | `tools/agents.env` → `CODEX_AUTO_ESCALATE` (on/off), `CODEX_ESCALATE_MAX` (cap, default `xhigh`) |
| Claude effort when Codex calls it | `tools/agents.env` → `CLAUDE_EFFORT`, `CLAUDE_MODEL` |
| Stronger Claude the second time it troubleshoots the same brief | `tools/agents.env` → `CLAUDE_ESCALATE` (on/off), `CLAUDE_ESCALATE_AT`, `CLAUDE_ESCALATE_MODEL` (default `claude-fable-5-2`), `CLAUDE_ESCALATE_EFFORT` (default `max`) |
| Effort of one Claude sub-agent | `effort:` in `.claude/agents/<name>.md` front matter |
| Effort of one Codex sub-agent | uncomment `model_reasoning_effort` in `.codex/agents/<name>.toml` |
| Who does what | `AGENTS.md` section 6 |
| Codex sandbox and network | `.codex/config.toml`; `tools/agents.env` → `CODEX_SANDBOX`, `CODEX_REVIEW_SANDBOX` |
| Whether runs show in the Codex app | `tools/agents.env` → `CODEX_TRANSPORT`, `CODEX_REVIEW_TRANSPORT` |
| Frozen method values, review checklist | `.agents/skills/tgml-methods/SKILL.md` and `configs/frozen.yaml` (with the human's approval) |
| Report structure, rubric | `.agents/skills/report-rubric/SKILL.md` |
| What Claude may run without asking | `.claude/settings.json` → `permissions` |
| Add a sub-agent | new `.claude/agents/<name>.md` and/or `.codex/agents/<name>.toml` |
| Add a shared skill | new `.agents/skills/<name>/SKILL.md`, then `tools/sync-skills.sh` |
| Tasks and owners | `.agents/BOARD.md` |
