# Intrinsic Geometry or Behavioral Supervision?

What a geometry-regularized autoencoder recovers of the head-direction circle.
Final project for CPSC 4840/6440 Geometric and Topological Methods in Machine
Learning (Fall 2026).

The project asks at which level (information, topology, metric) the
label-free geometry of thalamic head-direction (HD) activity matches the HD
circle, and when behavioral labels become necessary. One autoencoder family
carries every comparison: an autoencoder (AE), a geometry-regularized
autoencoder with a PHATE reference (GRAE), a supervised autoencoder with a
circular loss, and their hybrid. Every 2-D code is scored by a readout
ladder (rigid, monotone map, kNN) that separates metric, topology and
information. The full design is in [`docs/proposal.md`](docs/proposal.md).

> Status (2026-12-07): configuration frozen; full run complete and verified
> (`results/full/`, `figures/full/`); report draft in `report/main.pdf`.
> Numbers in `results/smoke/` come from a tiny smoke configuration and are not
> results.

## Install

Python 3.12 (macOS arm64 tested).

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt   # pinned; full lock in requirements-lock.txt
.venv/bin/pip install -e .                  # the tgml package in src/
```

## Data

One public session, `Mouse32-140822.nwb` (Peyrache et al. 2015; the pynapple
tutorial file, 36.6 MB). The download script fetches it from OSF and checks
its SHA-256:

```bash
.venv/bin/python scripts/download_data.py      # -> data/raw/Mouse32-140822.nwb
```

## Reproduce

```bash
./run_all.sh --smoke   # end-to-end check in about 4 minutes (tiny settings)
./run_all.sh           # full run, about 1-2 hours: every table and figure
make -C report         # report/main.pdf (numbers come from results/<run>/numbers.tex)
```

Four values the proposal left open were frozen before the full run, without
labels, by `scripts/freeze_provisional.py` (PHATE diffusion time from PHATE's
own entropy rule on fold 0; training steps from the autoencoder's validation
reconstruction error on fold 1). Its record is
`results/calibration/freeze.json`, with the validation curve in
`figures/calibration/ae_val_curve.pdf`. The pre-registered check that the 5°
margin is resolvable (fold 1, half-width of one paired contrast below 2.5°)
is in `results/calibration/h2_fold1/`.

Figure and table numbers below are those of `report/main.pdf`.

| Report output | Script that computes it |
| --- | --- |
| Table 1 (H1 audit), appendix Table 8 (bin widths) | `experiments/h1_audit.py` |
| Table 1 residual and tuning-curve-ring rows | `experiments/h1_residuals.py` |
| Table 2, Table 3 rows G_I/G_O/G_M and C1–C2, Figs. 2 and 4, appendix Table 4 (coverage, H5 symmetrized surrogate, γ, Fisher speed) | `experiments/h2_models_by_readouts.py` |
| Winding numbers and loop ratios of every code (prose, H2) | `experiments/h2_code_diagnostics.py` |
| Fig. 3a, Table 3 row C3, appendix Table 5 (label budget, H3) | `experiments/h3_label_budget.py` |
| Fig. 3b, Table 3 row C4, appendix Fig. 5 and Table 6 (nuisance titration, H4) | `experiments/h4_titration.py` |
| Untuned units under z-scoring (prose, H4) | `experiments/h4_untuned_zscore.py` |
| Post-hoc asymmetric-Poisson control (prose, H5; exploratory) | `experiments/x1_poisson_tuning_control.py` |
| Appendix Table 7 (fold 1: z-scored inputs, λ grids) | `experiments/s1_sensitivity.py` |
| Fig. 1 (model schematic) | `report/make_schematic.py` |
| Compact Figs. 2–3 from the saved results | `report/make_figures.py` |
| LaTeX for Tables 1–8 | `report/make_tables.py` |
| Every number in the report text (`\rv{...}` macros) | `report/make_numbers.py` |
| Video animations and slides | `slides/animations.py`, `slides/build_slides.py` |

`./run_all.sh` runs the experiment scripts in order; `make -C report` runs the
four `report/make_*.py` scripts and builds the PDF.

Every hyperparameter, threshold and seed is in
[`configs/frozen.yaml`](configs/frozen.yaml). Outputs go to `results/full/`
and `figures/full/` (smoke runs: `results/smoke/`, `figures/smoke/`).

## Layout

```
src/tgml/        data loading, folds, metrics, models, readouts, decoders,
                 topology, statistics
experiments/     one script per hypothesis, plus the sensitivity analysis
scripts/         data download and the label-free calibration
configs/         frozen configuration
results/         JSON/CSV/LaTeX outputs (smoke/, full/, calibration/)
figures/         figures written by the scripts
tests/           pytest suite (.venv/bin/pytest -q)
report/          NeurIPS-format report (LaTeX)
slides/          video slides
docs/            proposal, design and plans (course material in docs/course/ is kept locally, not in the repository)
```

## How this repository was built

The code was written by a team of AI agents under the author's direction:
Claude Code planned, troubleshot and reviewed; Codex implemented modules in
parallel from written briefs, and a separate Codex run verified each one.
The briefs, results and verifications are kept in `.agents/handoffs/`; the
setup is described in [`AGENT_SETUP.md`](AGENT_SETUP.md).
