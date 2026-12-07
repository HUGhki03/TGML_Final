# B6b: experiments/h2_models_by_readouts.py — Table 2, Fig. 2, decision gaps, H5 surrogate row

Effort: xhigh

## Goal
H2 (what supervision adds) and H5 (coverage and symmetry) share the same
fits: four arms × three coverages × folds × seeds, each code read by the
whole ladder. Produces Table 2, Fig. 2, the three decision gaps with their
classification, and the H5 rows.

## Context
- Read first: `AGENTS.md`, `.agents/skills/tgml-methods/SKILL.md`,
  `docs/proposal.md` "H2", "H5", "Baselines in every table", "Evaluation"
  (decision rule), `experiments/common.py` (B6), `tgml.stats` docstrings.
- Decisions already made:
  - Every paired contrast uses `experiments.common.paired_pooled(pred_store, (model_a, readout_a), (model_b, readout_b))`, which returns `(err_a, err_b, theta, t)` for `tgml.stats.paired_block_bootstrap` and raises if the two conditions were scored on different windows.
  - Coverages: `natural`, `balanced`, `13to1` (placement = seed index % 4).
  - Full labels (all 720 windows labeled) for H2.
  - Under 13:1 also train `sup_iw`: supervised AE with `sup_weight` =
    inverse sector frequency of the training windows (normalized to mean 1).
  - Gaps at natural coverage, full labels, pooled over folds' test windows,
    seeds averaged per window: G_I = GRAE(knn) − sup(knn);
    G_O = GRAE(monotone) − GRAE(knn); G_M = GRAE(rigid) − GRAE(monotone);
    each with `paired_block_bootstrap`, `classify_gap`, and the row from
    `decision_row`. Also the AE read through the same gaps.
  - C1 (non-inferiority: G_I < 5°) and C2 (G_M > 5° and G_O < 5°) p-values
    go into `results/<..>/contrasts.json` under keys "C1", "C2" (H3 and H4
    add "C3", "C4"; Holm is applied by whoever writes last — store raw p).
  - H5: scarce-quadrant penalty = error in the 3 scarce sectors under 13:1
    minus the same sectors' error under balanced, averaged over placements
    (smoke: one placement); γ from `log m(s,c) = a_s + b_c + γ log q(s,c)`
    with m = arc-length share per sector on held-out codes subsampled to
    equal counts per sector (6-harmonic conditional-mean curve) and q =
    training occupancy; symmetrized surrogate (`tgml.surrogate`) → AE and
    GRAE at the three coverages → GRAE rigid − monotone gap, real vs
    surrogate.
- Smoke: fold 0, one seed, smoke steps.

## Interfaces
- Consumes: `experiments.common` (B6), `tgml.*` (B1–B5).
- Produces: `results/<smoke|full>/h2_table2.{csv,tex,json}` (rows: arms +
  `sup_iw` + baselines PCA-2, PHATE-2, ridge, Bayes, chance,
  shifted-label; columns: rigid, monotone, knn, affine, head, recon MSE,
  radial CV; one block per coverage), `h2_gaps.json`, `h5_symmetry.json`,
  `contrasts.json` (C1, C2), `h2_predictions.npz`; `figures/<..>/fig2_codes.{pdf,png}`
  (rows: arms + surrogate GRAE; columns: coverages; test codes coloured by θ).

## Scope
- May change: experiments/h2_models_by_readouts.py
- Must not change: everything else.

## Done when
- [ ] `.venv/bin/python experiments/h2_models_by_readouts.py --smoke` exits 0 in under 10 minutes and writes every file above.
- [ ] Table 2 has no NaN except where a readout does not apply (e.g. `head` for AE/GRAE), and chance is 90 ± 5°.
- [ ] Final message: the smoke Table 2 at natural coverage (arms × readouts), the three gaps with intervals and classification, the decision row, and the wall time per fit (used to size the full run).

## Result (filled in by the receiver)

## Result — codex (implement), 2026-12-06 23:26, exit 0

B6b passed independent verification. In the smoke run, **GRAE’s information and ordering gaps closed. Its metric gap remained unresolved** because the 95% interval crossed the 5° margin. The decision row was unresolved for both GRAE and AE.

**Table 2 at natural coverage**, fold 0, seed 4840, all 720 training windows labeled. Readout errors are sector-balanced circular MAE in degrees. [Complete Table 2](</Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h2_table2.csv>) · [Figure 2](</Users/qianxiuqi/Desktop/TGML_Final/figures/smoke/fig2_codes.pdf>)

| Arm | Rigid | Monotone | kNN | Affine | Head | Recon. MSE | Radial CV |
|---|---:|---:|---:|---:|---:|---:|---:|
| AE | 28.64 | 23.15 | 13.20 | 24.45 | — | 0.139 | 0.449 |
| GRAE | 16.32 | 11.58 | 11.91 | 13.15 | — | 0.143 | 0.240 |
| Supervised AE | 23.83 | 12.03 | 11.33 | 14.49 | 11.35 | 0.146 | 0.214 |
| Hybrid | 15.30 | 11.65 | 11.49 | 12.02 | 11.53 | 0.152 | 0.239 |

Chance was **87.58°** at all three coverages. The natural-coverage Bayesian decoder scored **10.83°**.

| Decision gap | GRAE estimate [95% CI] | Classification | AE estimate [95% CI] | Classification |
|---|---:|---|---:|---|
| Information | 0.59° [0.20, 0.82] | Closed | 1.87° [1.11, 2.39] | Closed |
| Ordering | −0.33° [−0.70, 0.03] | Closed | 9.95° [7.56, 12.47] | Open |
| Metric | 4.74° [2.75, 6.32] | Unresolved | 5.49° [3.83, 6.84] | Unresolved |

Raw bootstrap p-values were **0/200 for C1** and **0.65 for C2**. On the symmetrized surrogate, GRAE’s natural-coverage metric gap was **0.13° [0.04, 0.20]**. The real-data occupancy slope was **γ = 0.130 [0.080, 0.174]**. H5 smoke results cover one scarce-quadrant placement. [Decision gaps](</Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h2_gaps.json>) · [H5 results](</Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h5_symmetry.json>)

**Files and commands.** The only source change was [h2_models_by_readouts.py](</Users/qianxiuqi/Desktop/TGML_Final/experiments/h2_models_by_readouts.py>). Nothing was committed.

- `.venv/bin/python experiments/h2_models_by_readouts.py --smoke` exited 0 in **100.8 s** and wrote every requested artifact. The 19 encoder fits took a median **0.398 s per 300-step fit**. The three Bayesian fits accounted for **85.3 s** combined.
- `.venv/bin/pytest -q` passed **122 tests**. Seven temporary B6b acceptance tests also passed. The independent rerun reproduced all 31 table rows and all three GRAE intervals.

No open implementation questions.
_Full log: .agents/handoffs/logs/B6b-codex-implement-20261206-231833.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24eb9-8f5c-7db1-8ba4-b63ca9f46a5f_

## Result — codex (review), 2026-12-06 23:29, exit 0

Both verification runs reproduced the smoke results. GRAE’s information and ordering gaps closed. Its metric-gap interval crossed 5°, leaving the decision row **unresolved** for both GRAE and AE.

**Findings, most serious first**

1. **The H5 Fisher-speed prediction remains untested.** The script exports held-out arc-length shares and their relationship to training occupancy. To test the remaining prediction, export sector-integrated Fisher speeds from the training-fitted tuning curves alongside the matching arc shares. [h2_models_by_readouts.py:469](/Users/qianxiuqi/Desktop/TGML_Final/experiments/h2_models_by_readouts.py:469) · [proposal.md:177](/Users/qianxiuqi/Desktop/TGML_Final/docs/proposal.md:177)
2. **The report’s Table 2 omits the paired intervals.** The six intervals are already correct in `h2_gaps.json`. Add a contrast panel beneath the LaTeX table using those values. This requires no additional fits. [h2_models_by_readouts.py:168](/Users/qianxiuqi/Desktop/TGML_Final/experiments/h2_models_by_readouts.py:168) · [proposal.md:221](/Users/qianxiuqi/Desktop/TGML_Final/docs/proposal.md:221)

**Smoke Table 2 at natural coverage.** Fold 0, seed 4840, 720 training windows and 1,840 held-out windows. Readout errors are sector-balanced circular MAE in degrees. [Complete Table 2](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h2_table2.csv) · [Figure 2](/Users/qianxiuqi/Desktop/TGML_Final/figures/smoke/fig2_codes.pdf)

| Arm | Rigid | Monotone | kNN | Affine | Head | Recon. MSE | Radial CV |
|---|---:|---:|---:|---:|---:|---:|---:|
| AE | 28.64 | 23.15 | 13.20 | 24.45 | — | 0.139 | 0.449 |
| GRAE | 16.32 | 11.58 | 11.91 | 13.15 | — | 0.143 | 0.240 |
| Supervised AE | 23.83 | 12.03 | 11.33 | 14.49 | 11.35 | 0.146 | 0.214 |
| Hybrid | 15.30 | 11.65 | 11.49 | 12.02 | 11.53 | 0.152 | 0.239 |

Chance was **87.58°** at all three coverages. The natural-coverage Bayesian decoder scored **10.83°**. All applicable cells across the 31 table rows were finite.

| Gap | GRAE estimate [95% CI] | Classification | AE estimate [95% CI] | Classification |
|---|---:|---|---:|---|
| Information | 0.59° [0.20, 0.82] | Closed | 1.87° [1.11, 2.39] | Closed |
| Ordering | −0.33° [−0.70, 0.03] | Closed | 9.95° [7.56, 12.47] | Open |
| Metric | 4.74° [2.75, 6.32] | Unresolved | 5.49° [3.83, 6.84] | Unresolved |

Independent calculations from the saved predictions reproduced all six gap estimates and interval bounds. Dense numerical integration and fixed-effects regression reproduced the H5 occupancy slope, **γ = 0.129515**. The custom verifier also reproduced all 35 scarce-quadrant penalty estimates. [Decision gaps](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h2_gaps.json) · [H5 results](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h5_symmetry.json)

**Commands and files.** The custom verifier and I each ran `.venv/bin/python experiments/h2_models_by_readouts.py --smoke`. Both runs exited 0, in **35.0 s** and **36.2 s** wall time. The 19 encoder fits took a median **0.266 s** and **0.274 s** per 300-step fit, respectively. The three Bayesian fits took 22–24 s combined. `.venv/bin/pytest -q -p no:cacheprovider` passed **123 tests**.

Verification regenerated every requested smoke artifact. The two runs produced identical predictions, table values, intervals and Figure 2 PNGs. Neither verifier edited source, configuration, tests or the brief. The B6b source fingerprint stayed stable during a concurrent change to `tests/test_common.py`. The two report items above remain open.

VERDICT: pass-with-notes
_Full log: .agents/handoffs/logs/B6b-codex-review-20261206-232627.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24ec0-cb8e-7060-a8c7-c74b0e205ee7_
