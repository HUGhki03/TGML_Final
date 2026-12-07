# Agent Team Setup and End-to-End Smoke Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. In this project, Part B tasks are executed by Codex through hand-off briefs (`.agents/handoffs/B*.md`) and verified by an independent Codex verifier; Claude Code reviews and troubleshoots.

**Goal:** Stand up the Claude Code + Codex team in this folder, then run every experiment of the proposal once, end to end, at smoke scale (minutes, not hours).

**Architecture:** Part A (Claude, inline) adapts the proven `~/Desktop/NDA_Final` agent setup to Python and adds parallel dispatch and mode/intensity knobs. Part B builds a small Python package `src/tgml/` plus four experiment scripts that each accept `--smoke`; independent modules are built by Codex in parallel, then integrated.

**Tech Stack:** Python 3.12.7, PyTorch 2.15, phate 2.0, ripser 0.6.15, DREiMac 0.3.0, h5py, scikit-learn, SciPy, matplotlib, pytest; Codex CLI 0.173 (`codex exec`); Claude Code CLI; LaTeX (NeurIPS style) for the report; python-pptx for slides.

**Spec:** `docs/agent-team-design.md` (agent team) and `docs/proposal.md` (science; source of truth for every value below).

## Global Constraints

- Python 3.12 in `.venv/`, versions pinned in `requirements.txt`; run everything as `.venv/bin/python`.
- Angles in radians internally, degrees only in reported errors and figures.
- Windows: 200 ms, at least 3 tracking samples; expected 9,176 wake windows, 31 `adn` + 18 other units (`feasibility_probe/README.md`).
- Folds: 5 contiguous blocks; fold k tests block k, validates block (k+1) mod 5, trains on the other three; 20 s guards on the training side of every boundary between blocks with different roles.
- Every fit uses exactly 720 training windows. Coverage designs: natural; balanced 60 per 30° sector; 13:1 = 6 in each of 3 adjacent sectors (placement p ∈ {0,1,2,3} starts at sector 3p) and 78 in each other sector.
- Error = sector-balanced circular MAE in degrees over twelve 30° sectors (chance 90°). Margin 5°.
- Models: AE (λ_g=0, λ_s=0), GRAE (0.1, 0), supervised AE (0, 1), hybrid (0.1, 1); encoder 31-64-32-2, mirrored decoder; Adam lr 1e-3, full batch.
- Every random step takes an explicit integer seed. All hyperparameters live in `configs/frozen.yaml`; `--smoke` reads its `smoke:` overrides.
- No file in `docs/course/` is edited. No commits unless the human asks.
- All code, comments, configs and the report in English.

## Review Focus

1. A fold whose training set after guards has fewer than 60 windows in some sector (balanced design infeasible): `sample_training` must raise `ValueError` naming the sector, not silently sample with replacement. Test in B1.
2. A code collapsed to near the origin (radius ≈ 0): readouts must return finite angles, and R0 must still produce an arc-length coordinate. Test in B3 with z = 1e-6 · ring.
3. Labels leaking into label-free arms: GRAE/AE training and the PHATE reference must not receive `theta`. Test in B2 that `train_model` for AE/GRAE gives identical weights when `theta` is permuted.
4. Tracking gaps: no window may straddle a gap with fewer than 3 samples; `theta` must have no NaN. Test in B1.
5. Smoke runs must not overwrite full-run outputs: `--smoke` writes under `results/smoke/` and `figures/smoke/`. Checked by B6 done-when.

---

## Part A — Agent team (Claude, inline)

### Task A1: Repository, data, environment

**Files:** Create `.gitignore`, `requirements.txt`, `README.md` (stub), `data/raw/Mouse32-140822.nwb` (copied, ignored); move course files to `docs/course/`.

- [ ] `git init`; `.gitignore` covers `data/raw/*`, `results/**/*.npz`, `.venv/`, `.agents/handoffs/logs/`, `.claude/settings.local.json`, `.DS_Store`, LaTeX build files.
- [ ] Move `lecpdf/`, `Instructions.pptx`, `Rubic.pdf`, `Proposal (1).pdf`, `Drew'sconcern.text` into `docs/course/`; `chmod -R a-w docs/course`.
- [ ] Copy the NWB from the session scratch folder; verify sha256 `1a919a033305b8f58b5c3e217577256183b14ed5b436d9c70989dee6dafe0f35`.
- [ ] `python3.12 -m venv .venv`; install pinned `requirements.txt`; verify `import torch, phate, ripser, dreimac, h5py, sklearn, pptx` succeeds.

### Task A2: Agent configuration

**Files:** `AGENTS.md`, `CLAUDE.md`, `AGENT_SETUP.md`, `.codex/config.toml`, `.codex/agents/{implementer,verifier,stats_reviewer}.toml`, `.claude/agents/{troubleshooter,stats-reviewer,rubric-reviewer}.md`, `.agents/skills/{agent-handoff,tgml-methods,nwb-data,report-rubric}/SKILL.md`, `.agents/skills/scientific-critical-thinking/` (copied from `~/Desktop/Project_NE_Learning`), `.agents/BOARD.md`, `tools/{_lib.sh,agents.env,codex-task.sh,codex-batch.sh,claude-task.sh,sync-skills.sh,board-summary.sh}`, `tools/templates/claude-settings.json`, `.claude/settings.json`.

- [ ] Adapt the NDA_Final files: R → Python; division of labor (design doc, verbatim) in `AGENTS.md`; `COLLAB_MODE`, `CODEX_EFFORT_IMPLEMENT`, `CODEX_EFFORT_VERIFY`, `MAX_PARALLEL`, `CLAUDE_EFFORT` in `tools/agents.env`.
- [ ] `tools/codex-batch.sh [--verify] [--parallel N] <brief>...`: runs `codex-task.sh` on each brief with at most N at once (default `MAX_PARALLEL`); with `--verify`, each finished brief gets `codex-task.sh --review --agent verifier`; prints a summary line per brief with its exit code.
- [ ] `tools/sync-skills.sh` links skills into `.claude/skills/`.
- [ ] Verify: `bash -n` on every script; `tools/codex-task.sh --dry-run` and `tools/codex-batch.sh --dry-run` print commands.

### Task A3: Trust and smoke hand-offs

- [ ] `tools/codex-task.sh --trust --review --effort low .agents/handoffs/T00-smoke.md` → Codex names the project question, the skills, and the three Codex agents.
- [ ] `tools/claude-task.sh --review "<list skills and agents>"` → Claude names the skills and three Claude agents.
- [ ] `tools/codex-batch.sh --parallel 2 T00a T00b` (two read-only briefs) → both exit 0, run concurrently (overlapping timestamps in logs).

---

## Part B — End-to-end smoke pipeline (Codex implements, Codex verifies, Claude reviews)

Smoke scale (in `configs/frozen.yaml` → `smoke:`): fold 0 only, 1 seed, 300 training steps, 10 PH shuffles, 300 landmarks, 200 bootstrap resamples, H3 budgets {12, 720} with 2 redraws, H4 doses decoy k ∈ {16} and scrambled 31, surrogate with GRAE only.

### Task B1: Config, data, splits, metrics (foundation; runs first, alone)

**Files:** Create `configs/frozen.yaml`, `src/tgml/__init__.py`, `src/tgml/config.py`, `src/tgml/data.py`, `src/tgml/splits.py`, `src/tgml/metrics.py`, `scripts/download_data.py`, `pyproject.toml` (package `tgml` under `src/`, editable install), `tests/test_data.py`, `tests/test_splits.py`, `tests/test_metrics.py`.

**Interfaces — Produces:**
- `load_config(path: str = "configs/frozen.yaml", smoke: bool = False) -> dict` (deep-merges `smoke:` when `smoke=True`).
- `@dataclass Session`: `counts: np.ndarray (n, U) int`, `theta: np.ndarray (n,) rad in [0, 2π)`, `t: np.ndarray (n,) s window start`, `ahv: np.ndarray (n,) rad/s`, `unit_group: np.ndarray (U,) str in {"adn","other"}`, `rem_counts: np.ndarray (m, U) int`, `rem_t: np.ndarray (m,)`.
- `load_session(nwb_path: str, bin_s: float = 0.2, min_samples: int = 3) -> Session` (h5py only; reuse logic from `feasibility_probe/probe_hd_dataset.py`).
- `preprocess(counts: np.ndarray, train_idx: np.ndarray, mode: str = "sqrt_center") -> np.ndarray` (`"sqrt_center"` or `"zscore"`; statistics from `train_idx` rows only; z-score variance floor from config).
- `@dataclass Fold`: `k: int`, `train_idx`, `val_idx`, `test_idx` (int index arrays into Session).
- `make_folds(t: np.ndarray, n_blocks: int = 5, guard_s: float = 20.0) -> list[Fold]`.
- `sample_training(train_idx: np.ndarray, theta: np.ndarray, design: str, n: int, seed: int, placement: int = 0) -> np.ndarray` (`design` ∈ {"natural","balanced","13to1"}).
- `label_mask(n_train: int, n_labels: int, seed: int) -> np.ndarray[bool]`.
- `sector_of(theta: np.ndarray, n_sectors: int = 12) -> np.ndarray[int]`.
- `circ_err_deg(pred: np.ndarray, true: np.ndarray) -> np.ndarray` (wrapped absolute error in [0, 180]).
- `sector_balanced_mae(pred: np.ndarray, true: np.ndarray, n_sectors: int = 12) -> float`.

- [ ] Tests first: `test_load_counts` (9,176 windows, 31 adn, 18 other, no NaN in theta); `test_folds_disjoint_and_guarded` (no index in two roles; every training index ≥ 20 s from a role boundary); `test_sample_designs` (sizes 720; balanced = 60/sector; 13to1 counts per sector for placement 1 = 78×9 and 6 in sectors 3,4,5); `test_balanced_infeasible_raises`; `test_metrics` (circ_err_deg(350°, 10°) = 20; random uniform preds give sector-balanced MAE within 90 ± 3 over 10,000 samples).
- [ ] Implement; `pytest tests/test_data.py tests/test_splits.py tests/test_metrics.py -q` passes.
- [ ] `scripts/download_data.py --out data/raw` downloads from `https://osf.io/jb2gd/download` only if the file is missing, then checks the sha256.

### Tasks B2–B5 (independent of each other; dispatched in parallel after B1)

#### Task B2: PHATE reference, autoencoder, training

**Files:** `src/tgml/reference.py`, `src/tgml/models.py`, `tests/test_models.py`.

**Consumes:** B1 interfaces. **Produces:**
- `phate_reference(X: np.ndarray, seed: int, cfg: dict) -> np.ndarray (n, 2)` (fixed diffusion time `cfg["phate"]["t"]`, SMACOF, centered, divided by scalar RMS).
- `class AE(nn.Module)`: `__init__(n_in: int, hidden=(64, 32), latent: int = 2)`; `forward(x) -> (z, x_hat)`.
- `hybrid_loss(x, x_hat, z, y_ref, theta, labeled, s, phi, lam_g, lam_s, r_min=0.05)` (exact code in `docs/proposal.md`).
- `MODEL_SPECS: dict[str, tuple[float, float]] = {"ae": (0, 0), "grae": (0.1, 0), "sup": (0, 1), "hybrid": (0.1, 1)}`.
- `orientation_from_reference(y_ref: np.ndarray, theta: np.ndarray, labeled: np.ndarray) -> tuple[int, float]` (s, φ0 that best align arg(y_ref) to θ on labeled windows).
- `@dataclass Trained`: `model: AE`, `s: int`, `phi: float`, `loss_curve: list[float]`.
- `train_model(X: np.ndarray, name: str, steps: int, seed: int, y_ref=None, theta=None, labeled=None, ...) -> Trained` (exact signature: `.agents/handoffs/B2.md`) (s = +1 for "sup", from the reference for "hybrid").
- `encode(tr: Trained, X: np.ndarray) -> np.ndarray (n, 2)`; `angle_head(tr: Trained, z: np.ndarray) -> np.ndarray` (θ̂ = s·arg z + φ, wrapped to [0, 2π)).

- [ ] Tests: `test_loss_matches_cos` (loss term equals 1 − cos(θ − s·arg z − φ) for s = ±1 on random inputs); `test_label_free_arms_ignore_theta` (AE and GRAE weights identical with θ permuted, same seed); `test_seed_determinism`; `test_sup_learns_ring` (300 steps on synthetic von Mises population: angle_head error < 20°).

#### Task B3: Readouts and decoders

**Files:** `src/tgml/readouts.py`, `src/tgml/decoders.py`, `tests/test_readouts.py`.

**Produces:** readout classes with `fit(z_all: np.ndarray, z_lab: np.ndarray, theta_lab: np.ndarray) -> self` and `predict(z: np.ndarray) -> np.ndarray` (radians):
- `RigidReadout(n_harmonics=4)`: Taubin circle center on `z_all`, closed Fourier curve (4 harmonics) around it, normalized arc length u ∈ [0, 1); labels fit rotation and reflection only. Also `radial_cv(z) -> float`.
- `MonotoneReadout(n_knots=6)`: θ̂ = φ + s·2π·C(u), C piecewise linear with increments softmax(w); fitted by minimizing mean (1 − cos) with s fixed by the rigid fit.
- `KNNReadout(k=None)`: k = min(10, ceil(n_lab / 12)); circular mean of neighbours' θ.
- `AffineReadout(alpha)`: ridge to (cos θ, sin θ) with fixed `alpha` from config.
- `class BayesDecoder` (exact interface: `.agents/handoffs/B3.md`; no separate `fit_tuning`) (`fit(counts, theta)`, `predict(counts)`; Poisson likelihood, 360 bins, flat prior) and `class RidgeDecoder`.

- [ ] Tests on synthetic codes: rotated and reflected noisy unit circle → Rigid error < 3°; warped ring θ' = θ + 0.6 sin θ → Rigid error > 10° and Monotone and KNN < 5°; collapsed code (1e-6 scale) → finite predictions; Bayes decoder on synthetic von Mises Poisson population < 10°.

#### Task B4: Audit and topology

**Files:** `src/tgml/audit.py`, `src/tgml/topology.py`, `src/tgml/surrogate.py`, `tests/test_topology.py`.

**Produces:**
- `hd_variance_share(counts, theta, train_idx, test_idx, n_harmonics) -> dict` with keys `supra_poisson_share`, `sqrt_total_share`, `equal_weight_r2`.
- `loop_stats(X: np.ndarray, seed: int, cfg: dict, density_filter: bool) -> dict` with `lifetimes` (sorted desc, H1) and `ratio` (first/second); pipeline: PCA 6 → density filter (drop 20% farthest from 20th neighbour) → maxmin landmarks → ripser maxdim 1.
- `unit_shift_null(counts, seed: int, n_shuffles: int, cfg: dict, density_filter: bool) -> np.ndarray` (null max lifetimes and ratios).
- `circular_coordinate(X, seed, cfg) -> np.ndarray` (DREiMac, density-filtered cloud).
- `symmetrized_surrogate(counts, theta, train_idx, seed) -> np.ndarray` (Reynolds-projected tuning: align preferred directions, average shape, 31 evenly spaced copies, Poisson draws along real θ).

- [ ] Tests: noisy circle point cloud → ratio > 2; two-blob cloud → ratio < 1.5; surrogate has same shape as input ADn counts and its tuning-curve preferred directions are spaced 360/31° ± 2°.

#### Task B5: Statistics

**Files:** `src/tgml/stats.py`, `tests/test_stats.py`.

**Produces:**
- `paired_block_bootstrap(err_a: np.ndarray, err_b: np.ndarray, true_theta: np.ndarray, t: np.ndarray, block_s: float, n_boot: int, seed: int, margin: float = 5.0) -> dict` with `diff` (sector-balanced MAE a − b), `lo`, `hi` (95%), `p_above_margin`, `p_below_margin`.
- `holm(pvals: list[float]) -> list[float]`.
- `classify_gap(lo: float, hi: float, margin: float = 5.0) -> str` ∈ {"closed", "open", "unresolved"} (closed: hi < margin; open: lo > margin).

- [ ] Tests: identical errors → diff 0 and CI contains 0; constant offset 10° → diff 10 and CI excludes 5; Holm on [0.01, 0.04, 0.03] = [0.03, 0.06, 0.06]; classify_gap(1, 4) = "closed", (6, 9) = "open", (3, 7) = "unresolved".

### Task B6: Experiments, smoke run end to end (after B2–B5)

**Files:** `experiments/common.py`, `experiments/h1_audit.py`, `experiments/h2_models_by_readouts.py`, `experiments/h3_label_budget.py`, `experiments/h4_titration.py`, `run_all.sh`.

- [ ] Each script: `--smoke`, `--config`, `--out`; writes `results/<smoke|full>/<name>.json` + `.csv` and figures to `figures/<smoke|full>/`; logs wall time per fit.
- [ ] h1 → Table 1 rows; h2 → Table 2 (4 models + PCA-2, PHATE-2, ridge, Bayes, chance, shifted-label control × R0/R1/R2/affine + G_I, G_O, G_M with classify_gap) and Fig. 2; also the surrogate row (H5) and 13:1 at placement 0; h3 → Fig. 3; h4 → Fig. 4.
- [ ] `./run_all.sh --smoke` finishes in under 20 minutes, exit 0; prints wall time per fit so the full-run budget can be set.

### Task B7: Report and slides skeleton (after B6; Claude writes prose, Codex builds)

**Files:** `report/main.tex` (NeurIPS style downloaded from neurips.cc into `report/`), `report/Makefile`, `slides/outline.md`, `slides/build_slides.py`.

- [ ] Six rubric sections with the exact headings; alternatives subsection (graduate requirement) in Conclusions; Table 1/2 and Figs. 2–4 pulled from `results/smoke` and `figures/smoke` by `\input`/`\includegraphics`.
- [ ] `make -C report` produces `report/main.pdf`; `.venv/bin/python slides/build_slides.py` produces `slides/tgml_final.pptx` with the 5 video topics.
