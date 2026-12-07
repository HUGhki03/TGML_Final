---
name: report-rubric
description: Structure, page budget and grading rubric for the CPSC 4840/6440 final project report (NeurIPS format, six fixed sections, graduate alternatives requirement), the code repository, and the video. Use when drafting or reviewing report/main.tex, README.md, slides, or the video script.
---

# Report, code and video rubric

> **Customize:** points and headings come from `docs/course/rubric.pdf` and
> `docs/course/final_project_instructions.pptx`; update both here if the
> course changes them.

Due **Sunday 2026-12-13, 23:59**. Report 80 + code 10 + video 10 = 100.

## Report (80): NeurIPS format, 4–5 pages main text

Exactly these six sections, in this order, with these headings:

| # | Heading | Pts | Must contain |
| --- | --- | --- | --- |
| 1 | Abstract | 10 | One paragraph: problem, approach, main result, ≥ 1 concrete finding with a metric vs a baseline (proposal: G_I and G_M with intervals, against the Bayesian decoder) |
| 2 | Introduction / Motivation | 10 | Problem; need and who benefits; bulleted contributions |
| 3 | Background / Related Work | 10 | Prior work, frameworks, their limitations and which ones this project addresses; citations |
| 4 | Methods / Model | 20 | Enough detail to reimplement: model, its properties and why chosen, preprocessing, loss, optimizer, hyperparameters. **Required: model schematic** (Fig. 1) |
| 5 | Empirical / Theoretical Results | 20 | Relevant dataset and why; generalization evidence (held-out blocks, CV, coverage shift, nuisance doses); ≥ 1 baseline. **Required: results tables with labelled metrics and units** (Tables 1–2) |
| 6 | Conclusions / Future Work | 10 | Findings and meaning; honest limitations and what failed; concrete next steps. **Graduate requirement: alternative methodologies** (proposal "Alternatives considered") |

Figures and tables count toward the section they support. Planned:
Fig. 1 schematic, Fig. 2 codes × coverage (+ surrogate row), Fig. 3 label
budget, Fig. 4 dose-response with persistence diagrams; Table 1 audit,
Table 2 models × readouts. Sweeps and sensitivity rows go to the appendix.

Style: NeurIPS LaTeX style from neurips.cc, kept in `report/`; build with
`make -C report`. Every number in the text comes from `results/full/` via a
generated `\input` snippet, never typed by hand.

## Code (10)

- README: what the project does, install commands, exact commands to train
  and evaluate, which script makes which table and figure.
- Dependencies: `requirements.txt` (pinned) and `requirements-lock.txt`.
- Reproducibility: fixed seeds; `configs/frozen.yaml`; `run_all.sh`.
- Data: `scripts/download_data.py` (sha256-checked); no large files committed.
- Must be a git repository (public link at submission; the human decides
  when to push).

## Video (10), ≤ 5 minutes, unlisted YouTube

Cover: (1) problem and why it matters, (2) approach with the schematic on
screen, (3) challenges and what failed, (4) results, with animations where
possible (codes forming during training, decoded vs tracked compass, code
ring switching to the decoy as dose grows), (5) future prospects. Agents
produce `slides/outline.md`, the `.pptx`, animations, and a script; the human
records and uploads, then checks the link in a logged-out window.
