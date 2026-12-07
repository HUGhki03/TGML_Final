# B6d: experiments/h4_titration.py — Fig. 4, contrast C4

Effort: xhigh

## Goal
H4: added activity breaks intrinsic geometry only when it is structured.
Append real-spike nuisance to the 31 ADn units at controlled doses and
measure the supervised benefit B = error(GRAE, knn) − error(hybrid, knn).

## Context
- Read first: `AGENTS.md`, `.agents/skills/tgml-methods/SKILL.md`
  (Nuisance), `docs/proposal.md` "Nuisance operations (H4)" and "H4
  Nuisance titration", `experiments/common.py` (B6), `tgml.topology`.
- Decisions already made:
  - Every paired contrast uses `experiments.common.paired_pooled(pred_store, (model_a, readout_a), (model_b, readout_b))`, which returns `(err_a, err_b, theta, t)` for `tgml.stats.paired_block_bootstrap` and raises if the two conditions were scored on different windows.
  - Nuisance columns are built from the session's counts and aligned to
    session windows, then passed to `prepare(..., extra_counts=...)`:
    - `untuned`: the 18 `other` units.
    - `decoy_k`: copies of k ADn units, each circularly shifted by one
      common lag of 60 s **within each of the 5 CV blocks** (no activity
      crosses a block boundary). Subsets are nested, drawn once with a fixed
      seed, stratified by preferred direction (sort units by preferred
      direction and take every (31/k)-th, rounded) so each subset tiles the
      circle; k from `cfg["nuisance"]["decoy_k"]` (smoke: 16, 31).
    - `scrambled`: the same 31 copies, each with its own lag (drawn
      uniformly in [60 s, block length − 60 s], seeded), within blocks.
    - Check |corr| of cos θ(t), sin θ(t) with cos/sin θ(t − lag) < 0.05 for
      the decoy lag; record the values; if it fails, report it (do not
      silently change the lag).
    - Dose ρ = added variance (sum of per-unit variances of centered sqrt
      counts of the appended columns) / variance of the 31 ADn columns.
  - Arms: grae, sup, hybrid at natural coverage, full labels. Dose 0 reuses
    nothing (smoke recomputes it).
  - Also report, per dose: the decoy-angle error (θ(t − lag) read by knn
    from each code) and the share of fits whose code follows the decoy
    (decoy error < real error).
  - C4: B(decoy, k = 31) − B(scrambled) at ρ ≈ 1, paired block bootstrap
    on per-window B; prediction: > 5°. Store raw p as "C4" in
    `contrasts.json` (merge). Then, if C1–C4 are all present, write
    `contrasts_holm.json` with Holm-adjusted p-values.
  - Persistence diagrams (`loop_stats`, filtered) of the input population
    (31 + k columns) at three doses: 0, smallest decoy, k = 31.
- Smoke: fold 0, one seed.

## Interfaces
- Consumes: `experiments.common` (B6), `tgml.*` (B1–B5).
- Produces: `results/<smoke|full>/h4_titration.{csv,json}`, `contrasts.json`
  ("C4" merged), optional `contrasts_holm.json`, `h4_predictions.npz`;
  `figures/<..>/fig4_titration.{pdf,png}` (left: B vs ρ with intervals,
  separate markers for untuned, decoy k, scrambled; right: three
  persistence diagrams).

## Scope
- May change: experiments/h4_titration.py
- Must not change: everything else (merge into contrasts.json with a
  read-modify-write; tolerate the file not existing yet).

## Done when
- [ ] `.venv/bin/python experiments/h4_titration.py --smoke` exits 0 in under 10 minutes and writes every file above.
- [ ] Final message: dose table (operation, k, ρ, B with interval, decoy error, share following decoy), the lag-correlation check, the C4 interval, wall time per fit.

## Result (filled in by the receiver)

## Result — codex (implement), 2026-12-06 23:24, exit 0

Implemented B6d in [h4_titration.py](/Users/qianxiuqi/Desktop/TGML_Final/experiments/h4_titration.py). On smoke fold 0 with one seed, **C4 was 31.08°** with a paired 95% interval of **[25.14°, 35.59°]**. None of the 200 bootstrap replicates fell at or below the 5° margin. The raw and Holm-adjusted smoke p-values were both 0.

| Operation | k | ρ | B, ° [95% CI] | Decoy MAE, ° (GRAE / supervised / hybrid) | Fits following decoy |
|---|---:|---:|---:|---:|---:|
| Baseline | 0 | 0.000 | 0.43 [0.06, 0.64] | 90.8 / 90.9 / 92.0 | 0/3 |
| Untuned | 18 | 0.213 | 0.16 [−0.32, 0.50] | 91.1 / 89.6 / 88.8 | 0/3 |
| Decoy | 16 | 0.524 | 4.00 [2.59, 5.41] | 56.8 / 57.6 / 58.0 | 0/3 |
| Decoy | 31 | 0.994 | 31.75 [25.98, 36.46] | 39.9 / 53.2 / 59.2 | 1/3 (GRAE) |
| Scrambled | 31 | 1.001 | 0.67 [−0.03, 1.30] | 93.2 / 89.9 / 90.9 | 0/3 |

The 60-second lag check passed on 8,600 observed angle pairs. Correlations were −0.0186 (cos–cos), 0.0353 (cos–sin), 0.0180 (sin–cos), and 0.0111 (sin–sin). Frozen per-unit preferred directions defined the nested subsets. Decoy-following comparisons used the same 675 calibration and 1,731 test windows with observed delayed angles.

`.venv/bin/python experiments/h4_titration.py --smoke` exited 0 in **11.41 s**, averaging **0.55 s per model fit** across 15 fits. `.venv/bin/pytest -q` passed 121 tests. Six targeted regression tests passed, and an independent rerun reproduced all 50 archived arrays and the C4 interval. [Figure 4](/Users/qianxiuqi/Desktop/TGML_Final/figures/smoke/fig4_titration.pdf) · [Dose table](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h4_titration.csv) · [Full diagnostics](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h4_titration.json)

**Open question for Claude before full-run interpretation.** All 720 training windows respected the 20-second guard, and every shift stayed within its CV block. The shifts nevertheless drew source spikes from the training-side guard for 16 of 720 decoy rows and 172 of 720 scrambled rows. The brief applies the guard to training windows and leaves its application to shifted source bins unspecified.
_Full log: .agents/handoffs/logs/B6d-codex-implement-20261206-231833.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24eb9-8f52-7821-b26b-10fbb6d5aec7_

## Result — codex (review), 2026-12-06 23:27, exit 0

**The smoke run reproduced C4 at 31.08° [25.14°, 35.59°].** Two findings prevent sign-off on the full H4 analysis.

1. **Shifted spikes bypass the 20 s training guard.** All 720 sampled training windows passed the guard, and every shift stayed inside its CV block. In smoke fold 0, however, excluded bins supplied spikes to 16 decoy and 172 scrambled training rows. In fold 2’s first seed, the counts were 25 and 355, with some source bins only 0.2 s from a test window. The two C4 conditions therefore have different exposure to activity near held-out boundaries. The smallest fix is to exclude candidate training windows if any source bin for either operation falls in a guard, then draw the same 720 windows for every dose. At least 2,867 candidates remain in each fold. [experiments/h4_titration.py:114](/Users/qianxiuqi/Desktop/TGML_Final/experiments/h4_titration.py:114)
2. **Held-out angles influence partial-dose unit selection.** I reproduced the frozen 16-unit subset from the raw recording. Holding spikes fixed and permuting only fold 0’s test angles before recalculating preferred directions changed four of the 16 unit identities. This affects the dose breakpoint. C4 uses all 31 units, so its membership is unaffected. Use preferred directions measured independently for these units, or obtain approval to select nested subsets from each fold’s training data. [experiments/h4_titration.py:95](/Users/qianxiuqi/Desktop/TGML_Final/experiments/h4_titration.py:95) · [Preferred-direction estimator](/Users/qianxiuqi/Desktop/TGML_Final/feasibility_probe/probe_hd_dataset.py:391)
3. **The full-run summary omits fold and seed stability.** It reports pooled intervals for B and C4, which can hide folds on opposite sides of 5°. Compute the per-fold and per-seed estimates from the archived predictions and flag contrasts that cross the margin between folds. This requires no refitting. [experiments/h4_titration.py:319](/Users/qianxiuqi/Desktop/TGML_Final/experiments/h4_titration.py:319) · [Proposal requirement](/Users/qianxiuqi/Desktop/TGML_Final/docs/proposal.md:192)

**Verified smoke results** for fold 0, one seed. B is the sector-balanced kNN error of GRAE minus hybrid.

| Operation | k | ρ | B, ° [95% CI] | Decoy MAE, ° (GRAE / supervised / hybrid) | Fits following decoy |
|---|---:|---:|---:|---|---:|
| Baseline | 0 | 0.000 | 0.43 [0.06, 0.64] | 90.8 / 90.9 / 92.0 | 0/3 |
| Untuned | 18 | 0.213 | 0.16 [−0.32, 0.50] | 91.1 / 89.6 / 88.8 | 0/3 |
| Decoy | 16 | 0.524 | 4.00 [2.59, 5.41] | 56.8 / 57.6 / 58.0 | 0/3 |
| Decoy | 31 | 0.994 | 31.75 [25.98, 36.46] | 39.9 / 53.2 / 59.2 | 1/3 (GRAE) |
| Scrambled | 31 | 1.001 | 0.67 [−0.03, 1.30] | 93.2 / 89.9 / 90.9 | 0/3 |

The **60 s lag check passed** on 8,600 observed pairs. Correlations were −0.0186 (cos–cos), 0.0353 (cos–sin), 0.0180 (sin–cos), and 0.0111 (sin–sin), all within ±0.05. Independent resampling of the 1,840 test windows in 20 wall-clock blocks reproduced every B interval and the C4 interval. Zero of 200 C4 replicates fell at or below 5°.

**Commands and files.** `.venv/bin/python experiments/h4_titration.py --smoke` exited 0 in **15.65 s**, averaging **0.609 s per model fit** across 15 fits. The delegated verifier reproduced C4 in a separate run. `.venv/bin/pytest -q -p no:cacheprovider` passed **123 tests**. The runs regenerated the smoke CSV, LaTeX table, JSON diagnostics, prediction archive, raw and Holm contrast files, and Figure 4 PDF and PNG. Source, config, and test fingerprints matched before and after verification. [Dose table](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h4_titration.csv) · [Diagnostics](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h4_titration.json) · [Figure 4](/Users/qianxiuqi/Desktop/TGML_Final/figures/smoke/fig4_titration.pdf)

**Open decision for Claude and the author.** If independent preferred directions are unavailable for these units, fold-specific selection requires approval to change the once-fixed subset design.

VERDICT: fail
_Full log: .agents/handoffs/logs/B6d-codex-review-20261206-232437.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24ebf-1c53-7db2-8b0a-816f7bbe1cf2_

_Auto-escalation: verifier returned VERDICT: fail (applied by Claude; verify ran before the escalation script); effort stays at xhigh (cap xhigh)._

## Claude troubleshooting, round 1, 2026-12-06 23:35

Verifier findings accepted; decisions and fixes are in `.agents/handoffs/B6df.md`. A second round on this task runs the troubleshooter on Fable 5.2 at effort max.
