# Design: Claude Code + Codex agent team for the TGML final project

Date: 2026-12-06. Status: **approved** by the human on 2026-12-06 (approach A; user-level changes 1–2 approved; course files moved). Answers: graduate section (alternatives required); how λ_g = 0.1 was chosen in the pilot is unknown, so it is treated as possibly label-informed.

## Intent

Finish the CPSC 4840/6440 final project within three days (target: Wednesday
2026-12-09), with the course deadline as the hard stop (Sunday 2026-12-13
23:59). In scope: all code, all experiments in the proposal (H1–H5), all
figures, an English report draft, and slides for the video. The human records
the video.

Two agent systems share the folder. The division of labor, as the human set
it, is written into `AGENTS.md`:

> All parallel work that has a clear goal, plus command execution and
> verification, goes to Codex (multiple agents). Anything that needs fuzzy
> reasoning, open-ended thinking, or troubleshooting goes to Claude Code.

## Goals

- One shared rule file (`AGENTS.md`) read by both systems; `CLAUDE.md` imports it.
- Claude Code leads: plans, writes frozen task briefs, dispatches Codex jobs in
  parallel, reads results, troubleshoots failures, interprets results, writes
  the report prose and the slide narrative.
- Codex runs N briefs in parallel (implement), then independent Codex
  verification runs (read-only re-run and checks) before any number reaches the
  report.
- Every knob the human may want to change lives in one file,
  `tools/agents.env`: collaboration mode, reasoning effort per role, parallel
  cap, sandbox, network, transport (Codex app vs local).
- All config files are in English and commented with `Customize:` notes.

## Non-goals

- No official `openai/codex-plugin-cc` for now (needs Node; not installed). The
  settings template keeps it as a commented, optional add-on.
- No third-party orchestration code from GitHub. Ideas only.
- No commits or pushes unless the human asks.

## Approaches considered

| | Approach | Trade-off | Decision |
|---|---|---|---|
| A | Claude leads; shell dispatcher around `codex exec` (proven in `NDA_Final`), plus a parallel batch runner | Full control of parallelism, effort, logs, verification; no Node | **Chosen** |
| B | Official Codex plugin for Claude Code (`/codex:rescue`, `/codex:review`) | Official, but needs Node; one task at a time; no per-role effort | Optional later |
| C | Codex leads, calls `claude -p` for hard reasoning | Native Codex sub-agents, but the Claude bridge is the fragile link | Kept as a switchable mode |

## Collaboration modes (`COLLAB_MODE` in `tools/agents.env`)

| Mode | Who plans | Who implements | Verification |
|---|---|---|---|
| `split` (default) | Claude | Codex, in parallel | Independent Codex verifier on every result; Claude reviews interpretation |
| `cross-check` | Claude | Codex | As `split`, plus a Claude `stats-reviewer` pass on each result (slower, stricter) |
| `codex-leads` | Codex | Codex | Codex verifier; Codex calls Claude (`tools/claude-task.sh`) for troubleshooting and interpretation |
| `claude-solo` | Claude | Claude sub-agents | Claude reviewers (fallback when Codex quota or the app is unavailable) |

## Intensity knobs (`tools/agents.env`)

- `CODEX_EFFORT_IMPLEMENT` (default `high`), `CODEX_EFFORT_VERIFY` (default
  `xhigh`), `CODEX_MODEL` (empty = user config).
- `MAX_PARALLEL` (default 4): Codex jobs running at once.
- `CLAUDE_MODEL`, `CLAUDE_EFFORT` for `claude -p` runs called from Codex.
- Claude sub-agents pin `model:` and `effort:` in their front matter.
- `.codex/config.toml`: main-session effort, sandbox `workspace-write`,
  `network_access = true`, sub-agent concurrency.

## Files

Adapted from `~/Desktop/NDA_Final` (same pattern, R replaced by Python):

```
AGENTS.md                 shared rules (project, data, layout, Python conventions,
                          analysis rules, division of labor, modes, safety)
CLAUDE.md                 @AGENTS.md + Claude's role and delegation routes
AGENT_SETUP.md            how it fits together, one-time setup, customization map
.codex/config.toml        Codex project defaults (loads once the project is trusted)
.codex/agents/            implementer.toml, verifier.toml, stats_reviewer.toml
.claude/agents/           troubleshooter.md, stats-reviewer.md, rubric-reviewer.md
.agents/skills/           agent-handoff, tgml-methods, nwb-data, report-rubric
                          (+ scientific-critical-thinking copied from Project_NE_Learning)
.claude/skills/           symlinks to .agents/skills (tools/sync-skills.sh)
.agents/BOARD.md          task board, seeded with the experiment tasks
.agents/handoffs/         one brief per task; results appended; logs/ git-ignored
tools/agents.env          every knob above
tools/codex-task.sh       one brief -> Codex (implement or --review)
tools/codex-batch.sh      many briefs -> Codex in parallel (MAX_PARALLEL), then
                          optional --verify pass on each
tools/claude-task.sh      one brief -> Claude Code (Codex -> Claude)
tools/sync-skills.sh, tools/board-summary.sh, tools/_lib.sh
tools/templates/claude-settings.json   proposed .claude/settings.json
```

Project layout:

```
docs/course/      lecture PDFs, rubric, instructions, TA note, first proposal (moved here, read-only)
docs/proposal.md  the revised proposal, exported from the Claude Doc (source of truth for agents)
src/tgml/         Python package: data loading, models, readouts, metrics, stats
scripts/          numbered entry points 00_download.py, 01_audit.py, ...
tests/            pytest checks for losses, readouts, CV splitting
data/raw/         NWB files (git-ignored)
results/          JSON / NPZ outputs (git-ignored except small summaries)
figures/          figures written by scripts
report/           report.md -> PDF via pandoc + xelatex
slides/           slide outline (Claude) and generated .pptx (Codex, python-pptx)
feasibility_probe/  unchanged
```

## Environment (checked 2026-12-06)

- Python 3.12.7 (Homebrew). One `.venv` resolves every package: torch 2.15.0,
  phate 2.0.0, ripser 0.6.15, dreimac 0.3.0, pynwb 4.2.0, numpy 2.5.5,
  scipy 1.18.1, scikit-learn 1.9.1. The earlier two-environment split is not
  needed. Pinned in `requirements.txt`.
- Codex CLI 0.173 (inside ChatGPT.app), logged in, app-server running;
  `codex exec` works here with network inside the sandbox.
- Claude CLI from the VS Code extension (used by `tools/claude-task.sh`).
- pandoc and xelatex present for the report PDF.
- Data: `Mouse32-140822.nwb` copied from the session scratch folder into
  `data/raw/`, sha256 checked; a download script covers a fresh clone.

## One-time steps that touch user-level config (need the human's OK)

1. Trust this folder in Codex so `.codex/config.toml` and `.codex/agents/` load
   (adds one `[projects."…/TGML_Final"] trust_level = "trusted"` entry to
   `~/.codex/config.toml`).
2. Copy `tools/templates/claude-settings.json` to `.claude/settings.json`
   (permissions for the venv and tools scripts, board summary at session start).

## Left to the builder

- Exact task split on the board (the plan step), brief wording, test cases.
- Fit-count budget: the first Codex task times one fit; the plan scales seeds
  and folds to fit the three days and reports what was cut.
