---
name: tgml-methods
description: Frozen method values for the TGML head-direction project (preprocessing, folds and guards, coverage designs, models and losses, readout ladder, persistent homology, statistics, decision rule) and the review checklist every verifier applies. Use when implementing or reviewing anything in src/tgml/ or experiments/.
---

# Methods and review checklist

> **Customize:** values here mirror `docs/proposal.md` and must match
> `configs/frozen.yaml`. Change a value in all three places, and only with the
> human's approval: these are pre-registered.

## Frozen values

**Data and preprocessing**
- Inputs: 31 ADn units; spike counts → `sqrt` → centered with training-window
  means (primary). Per-unit z-score with a variance floor is a sensitivity
  analysis only.

**Folds** (`tgml.splits.make_folds`)
- Wake cut into 5 contiguous, equal-duration blocks by wall-clock time.
- Fold k: test = block k, validation = block (k+1) mod 5, train = the other
  three.
- Guards: remove 20 s from the **training side** of every boundary between
  blocks with different roles.

**Training sets** (`tgml.splits.sample_training`)
- Exactly 720 windows per fit.
- `natural`: uniform random 720 of the fold's training windows.
- `balanced`: 60 per 30° sector.
- `13to1`: 6 in each of 3 adjacent sectors (placement p ∈ {0,1,2,3} → sectors
  3p, 3p+1, 3p+2), 78 in each of the other 9. Seed s uses placement s mod 4,
  so four seeds cover the C4 orbit.
- If a design is infeasible in a fold, raise `ValueError`; never sample with
  replacement.

**Models** (`tgml.models`)
- Encoder 31-64-32-2 MLP (ReLU), mirrored decoder; n_in = 31 + k with k
  appended units (H4).
- Loss: `MSE(x, x̂) + λ_g MSE(z, y) + λ_s mean_L[1 − cos(θ − s·arg z − φ)]`
  (exact code: `docs/proposal.md`, "Implementation").
- Arms: AE (0, 0), GRAE (0.1, 0), supervised AE (0, 1), hybrid (0.1, 1).
- PHATE reference y: 2-D, fitted on the 720 training windows, fixed diffusion
  time, SMACOF, fixed seed, centered and divided by one scalar RMS. No labels.
- s: +1 for the supervised AE; for the hybrid, the sign that best aligns
  arg(y) with θ on labeled windows, which also initializes φ.
- Full batch, Adam lr 1e-3, one fixed step count for all models (set on fold
  1 from the AE's validation reconstruction error).

**Readouts** (`tgml.readouts`), all fitted on the same labeled windows
- R0 rigid: Taubin circle center on all training codes (label-free), closed
  Fourier curve with 4 harmonics around it, normalized arc length u; labels
  fit rotation and reflection only.
- R1 monotone: θ̂ = φ + s·2π·C(u), C piecewise linear, 6 knots, increments
  softmax(w).
- R2 kNN: circular mean of k = min(10, ⌈n_L/12⌉) nearest training codes.
- Affine (side reference): ridge to (cos θ, sin θ), fixed penalty.
- Report radial coefficient of variation of every code.

**Baselines**: PCA-2, PHATE-2 (held-out window = mean of 5 nearest training
windows' coordinates), 31-D ridge decoder, Bayesian Poisson decoder (Fourier
tuning curves), chance 90°, time-shifted-label control (≥ 60 s shift).

**Topology** (`tgml.topology`)
- PCA to 6 dims → density filter (drop the 20% of windows farthest from their
  20th neighbour) → 1,000 maxmin landmarks → ripser, maxdim 1.
- Null: shift each unit's spike train by an independent lag, rerun the
  pipeline, ≥ 200 shuffles (smoke: 10). Report filtered and unfiltered.

**Nuisance (H4)**: untuned = the 18 other units; decoy = copies of k ADn units
shifted by one common 60 s lag **inside each CV block** (stratified nested
subsets, k ∈ {16, 24, 31}); scrambled = 31 copies with independent lags;
|corr| between cos/sin θ(t) and θ(t − lag) < 0.05.

**Statistics** (`tgml.stats`)
- Error: sector-balanced circular MAE (°), per-sector errors pooled over test
  blocks, averaged over 12 sectors. Chance 90°.
- Per-window errors averaged over seeds before resampling.
- Paired block bootstrap, 20 s blocks, 10,000 resamples (smoke: 200);
  one-sided p against the 5° margin; Holm over C1–C4.
- Gap classification: closed if CI upper < 5°, open if CI lower > 5°, else
  unresolved.

## Review checklist

Verifiers apply every item that touches the files under review.

1. **Label leakage:** θ reaches no AE/GRAE loss, no PHATE reference, no
   label-free step count or selection. Test: permuting θ leaves AE/GRAE
   weights unchanged.
2. **Fold leakage:** no index in two roles; guards applied on the training
   side; preprocessing statistics from training rows only; PCA/kNN/PHATE
   fitted on training windows only.
3. **Angles:** no `np.mean`/`np.std` on angles; errors wrapped to [0°, 180°];
   radians internally, degrees only for reporting.
4. **Design sizes:** every fit uses 720 windows; balanced and 13:1 sector
   counts exact; infeasible designs raise.
5. **Randomness:** every random call takes an explicit seed; re-running gives
   identical numbers.
6. **Pseudo-replication:** intervals from block bootstrap (20 s), not from
   per-window i.i.d. resampling; seeds averaged per window first.
7. **Smoke isolation:** `--smoke` writes only under `results/smoke/` and
   `figures/smoke/`.
8. **Interfaces:** function names, parameters and return types match the
   brief and the plan in `docs/superpowers/plans/`.
9. **Sanity anchors:** 9,176 windows; 31 + 18 units; Bayesian decoder
   ≈ 10° sector-balanced on the full training block; chance ≈ 90°. A large
   deviation is a finding, not something to tune away.
