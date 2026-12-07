# AGENTS.md — shared rules for every agent in this project

This file is the single source of truth for **all** agents working here:
Codex reads it natively, and Claude Code imports it from `CLAUDE.md`.
Put a rule here once; do not copy it into tool-specific files.

> **Customize:** edit any section freely. Sections marked `<!-- EDIT -->`
> are the ones you are most likely to change. Collaboration mode and
> intensity are set in `tools/agents.env` (section 6 explains them). Keep this
> file under 32 KiB (Codex's default `project_doc_max_bytes`).

---

## 1. Project <!-- EDIT -->

- **Course:** CPSC 4840/6440 Geometric and Topological Methods in Machine
  Learning, final project. The author is in the **graduate** section, so the
  report must also discuss alternative methods.
- **Question:** At which level (information, topology, metric) does the
  label-free geometry of thalamic head-direction (HD) activity match the HD
  circle, and when do behavioral labels become necessary?
- **Approach:** one autoencoder family; four arms that differ only in the loss
  (AE, GRAE with a PHATE geometry term, supervised AE with a circular loss,
  hybrid); every 2-D code scored by a readout ladder (rigid R0, monotone R1,
  kNN R2, affine side reference).
- **Proposal (source of truth):** `docs/proposal.md`, exported from
  https://claude.ai/artifact/LKgGLq8zx1x6cxaXL3r4vv. Hypotheses H1–H5,
  contrasts C1–C4, decision rule (gaps G_I, G_O, G_M), and every frozen
  value are there. Do not change a frozen value without the human.
- **Deliverables:** (1) report PDF, NeurIPS format, 4–5 pages, six fixed
  section headings (80 pts); (2) git repository that reproduces every table
  and figure (10 pts); (3) video ≤ 5 min (10 pts; agents prepare slides and
  a script, the human records).
- **Dates:** internal target Wednesday 2026-12-09 for all experiments, figures
  and a report draft; course deadline Sunday 2026-12-13 23:59.

## 2. Data <!-- EDIT -->

- One session: `Mouse32-140822.nwb` (Peyrache et al. 2015; pynapple tutorial
  file, https://osf.io/jb2gd/download, 36,589,592 bytes, sha256
  `1a919a033305b8f58b5c3e217577256183b14ed5b436d9c70989dee6dafe0f35`).
- Local copy: `data/raw/Mouse32-140822.nwb` (git-ignored). Fresh clone:
  `.venv/bin/python scripts/download_data.py`.
- Read with **h5py** only. Paths, units and known quirks: skill `nwb-data`.
- Expected after windowing: 9,176 wake windows of 200 ms with ≥ 3 tracking
  samples; 31 `adn` + 18 other thalamic units; REM 12,825 windows.

## 3. Folder layout

| Path | Contents | Who writes |
| --- | --- | --- |
| `docs/course/` | Lectures, rubric, instructions, TA feedback, first proposal (read-only) | human |
| `docs/proposal.md` | Revised proposal (exported) | human / Claude |
| `docs/superpowers/` | Design and implementation plans | Claude |
| `configs/frozen.yaml` | Every hyperparameter, threshold and seed; `smoke:` overrides | Claude (values), Codex (wiring) |
| `src/tgml/` | Python package: data, splits, metrics, models, readouts, decoders, topology, stats | Codex |
| `experiments/` | `h1_audit.py`, `h2_models_by_readouts.py`, `h3_label_budget.py`, `h4_titration.py` | Codex |
| `scripts/` | `download_data.py` and small utilities | Codex |
| `tests/` | pytest tests, one file per module | Codex |
| `data/raw/` | NWB file (git-ignored) | scripts |
| `results/{smoke,full}/` | JSON/CSV tables (large arrays git-ignored) | scripts |
| `figures/{smoke,full}/` | Figures written by scripts | scripts |
| `report/` | `main.tex`, NeurIPS style, `Makefile` | Claude (prose), Codex (build, tables) |
| `slides/` | `outline.md` (Claude), `build_slides.py` → `.pptx` (Codex) | both |
| `feasibility_probe/` | Exploratory probe (frozen; do not edit) | — |
| `tools/` | Agent scripts and `agents.env` | human / Claude |
| `.agents/` | Shared skills, task board, hand-off briefs | agents |

## 4. Coding conventions (Python)

- Python 3.12 in `.venv/`; always run `.venv/bin/python` / `.venv/bin/pytest`
  from the project root. The package is installed editable (`pip install -e .`).
- Dependencies pinned in `requirements.txt` (lock: `requirements-lock.txt`).
  Ask the human before adding a package; record it in both files.
- PEP 8, type hints on public functions, NumPy-style docstrings with shapes
  and units (e.g. `theta: (n,) radians`).
- Angles in **radians** internally, degrees only in reported errors and
  figures. Use circular statistics for anything angular.
- Every random step takes an explicit integer `seed`
  (`np.random.default_rng(seed)`, `torch.manual_seed(seed)`); no global RNG.
- Every hyperparameter comes from `configs/frozen.yaml` through
  `tgml.config.load_config`; no magic numbers in experiment code.
- Experiment scripts take `--smoke` (tiny settings, outputs under
  `results/smoke/`, `figures/smoke/`) and never overwrite full-run outputs.
- Figures: labelled axes with units, colour-blind-safe palette, saved by code
  as PDF and PNG. Tables: CSV plus a LaTeX snippet for the report.
- Comment the *why*, not the *what*.

## 5. Analysis rules that protect the result

These come from the proposal and the rubric; breaking them invalidates a
conclusion.

1. **No labels in label-free arms.** Head angle never enters the AE or GRAE
   loss, the PHATE reference, the step count, or any label-free model
   selection.
2. **Blocked cross-validation only.** Five contiguous time blocks with 20 s
   guards; never random windows (neighbouring windows leak).
3. **Exactly 720 training windows per fit**; one labeled set shared by all
   models in a comparison.
4. **Sector-balanced circular MAE** (twelve 30° sectors) is the only error
   measure; 5° is the only margin.
5. **Paired block bootstrap** (20 s blocks) for every interval; seeds are
   averaged per window before resampling.
6. Report every run, including failures and results against the hypotheses;
   do not drop or re-run seeds to change an outcome.
7. Exploratory numbers in `feasibility_probe/` motivate; they are not
   results. A full-run number that reverses one is reported as a
   discrepancy.

Method details and the review checklist: skill `tgml-methods`. Report
structure and rubric: skill `report-rubric`.

## 6. Multi-agent coordination

Two agent systems share this folder: **Claude Code** and **Codex**. Each can
also run its own sub-agents (`.claude/agents/`, `.codex/agents/`).

### Division of labor (set by the human)

> All parallel work that has a clear goal, plus command execution and
> verification, goes to Codex, run as multiple agents. Anything that needs
> fuzzy reasoning, open-ended thinking, or troubleshooting goes to Claude
> Code.

In practice:

| Kind of work | Owner |
| --- | --- |
| Planning, splitting work into briefs, choosing what runs next | Claude |
| Implementing a module, script, test, figure, table, or build step with a clear "Done when" | Codex (`implementer`), in parallel when briefs do not overlap |
| Running experiments and long commands | Codex |
| Verifying finished work (re-run, recompute, checklist) | Codex (`verifier`, `stats_reviewer`) — never the same run that implemented it |
| Diagnosing failures, a verifier "fail", a result that looks wrong | Claude (`troubleshooter`) |
| Interpreting results against the decision rule; deciding what a number means | Claude |
| Report prose, slide narrative, video script | Claude; Codex builds the PDF, tables and `.pptx` |
| Anything that needs the human's judgement (scope, a frozen value, the headline) | Ask the human |

### Collaboration modes (`COLLAB_MODE` in `tools/agents.env`)

| Mode | Who plans | Who implements | Verification |
| --- | --- | --- | --- |
| `split` (default) | Claude | Codex, in parallel | Independent Codex verifier on every brief; Claude reviews interpretation |
| `cross-check` | Claude | Codex | As `split`, plus Claude `stats-reviewer` on every result (slower, stricter) |
| `codex-leads` | Codex | Codex | Codex verifier; Codex calls Claude (`tools/claude-task.sh`) for troubleshooting and interpretation |
| `claude-solo` | Claude | Claude sub-agents | Claude reviewers (fallback when Codex is unavailable or out of quota) |

Intensity (reasoning effort per role, parallel cap, models) is also set in
`tools/agents.env`; per-agent pins are in each agent file. Effort escalates
on its own: each verifier `fail` raises that task's effort one level
(`CODEX_AUTO_ESCALATE`, `CODEX_ESCALATE_MAX`; details in skill
`agent-handoff`).

### Protocol

- **Task board:** `.agents/BOARD.md`. Claim a task (owner, status) before you
  start; one owner per task.
- **File ownership:** a brief lists the files it may change. Do not edit a
  file listed under an open task you do not own. Briefs in one parallel batch
  must not share a "May change" path (`tools/codex-batch.sh` refuses).
- **Hand-offs:** briefs in `.agents/handoffs/`, written with the skill
  `agent-handoff`. Commands:
  - `tools/codex-batch.sh --verify B2.md B3.md ...` (Claude → Codex, parallel, then verify)
  - `tools/codex-task.sh B2.md` / `--review` (Claude → Codex, one brief)
  - `tools/claude-task.sh B2.md` (Codex → Claude, troubleshooting)
- **Review rule:** no number reaches `report/` until a verifier other than its
  implementer has passed it.
- **Git:** do not commit, push, or rewrite history unless the human asks.
  Leave changes uncommitted so diffs can be reviewed.

## 7. Safety and boundaries

- Never commit or upload `data/raw/`, `.env`, tokens, or large arrays.
- Do not edit `docs/course/` or `feasibility_probe/`.
- Do not modify user-level config (`~/.codex`, `~/.claude`, shell profiles);
  propose the change to the human instead.
- Downloads only from PyPI, OSF (the data file above), neurips.cc (style
  files), and GitHub repos the human has approved.
- Network is allowed for Codex in this folder; use it only for the sources
  above.

## 8. Language

- All code, comments, config files, briefs, and the report: **English**.
- Chat with the human in the language they write in (currently Chinese).
