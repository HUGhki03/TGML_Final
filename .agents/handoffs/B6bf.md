# B6bf: H2/H5 follow-up — contrast panel, fold/seed spread, Fisher speed

Effort: xhigh

## Goal
Close the B6b verifier notes (see `B6b.md`, "Result — codex (review)") and add the proposal's fold/seed stability reporting to every H2 contrast.

## Context
- Read first: `AGENTS.md`, `.agents/skills/tgml-methods/SKILL.md`, `.agents/handoffs/B6b.md` (brief and results), `docs/proposal.md` "Evaluation" (Inference: "Seed and fold spread is reported beside every interval, and a contrast whose position relative to the margin differs between folds is reported as unstable"), "Diagnostics of the codes" (arc-length share and Fisher speed) and "H5".
- Decisions already made (Claude):
  1. **Spread.** For every gap (G_I, G_O, G_M, for GRAE and for AE) call `common.contrast_spread(pred_store, a, b, margins=(-5.0, 5.0))` with the same (model, readout) pairs as the gap; for C1 use `margins=(5.0,)` on G_I, for C2 `margins=(5.0,)` on G_M and on G_O. Store `by_fold`, `by_seed`, `fold_range`, `unstable` next to each interval in `h2_gaps.json`, and mark an unstable gap in the decision row's notes.
  2. **Contrast panel.** Under the Table 2 LaTeX, add a panel: rows G_I, G_O, G_M; columns GRAE estimate [95% CI], classification, fold range, and the same for AE. Values come from `h2_gaps.json`; no refits.
  3. **Fisher speed (H5 "m follows Fisher speed").** For each fit's training windows, fit square-root-count tuning curves ĝ_u(θ) of the 31 ADn units by OLS on the Fourier design of `tgml.audit` with the per-unit orders `K` that `tgml.audit.hd_variance_share` returns for the same rows. Fisher speed v(θ) = ‖dĝ(θ)/dθ‖ on a 360-bin grid (`cfg["decoders"]["n_angle_bins"]`); integrate it over each 30° sector and normalize to shares F_s summing to 1. In `h5_symmetry.json`, per arm × coverage × fold × seed, store F_s next to the arc-length shares m_s already computed, plus the Spearman correlation and the least-squares slope of log m_s on log F_s across the 12 sectors. Summarize GRAE at each coverage (mean over folds and seeds, with min–max).

## Interfaces
- Consumes: `experiments.common` (`paired_pooled`, `contrast_spread`), `tgml.audit.hd_variance_share`, `tgml.stats`.
- Produces: same files as B6b, with `h2_gaps.json` spread entries, the LaTeX contrast panel in `h2_table2.tex`, and Fisher-speed entries in `h5_symmetry.json`.

## Scope
- May change: experiments/h2_models_by_readouts.py
- Must not change: everything else.

## Done when
- [ ] `.venv/bin/python experiments/h2_models_by_readouts.py --smoke` exits 0 in under 10 minutes.
- [ ] `h2_table2.tex` contains the contrast panel; `h2_gaps.json` has spread entries for all six gaps and for C1/C2; `h5_symmetry.json` has F_s, the correlation and the slope.
- [ ] The smoke Table 2 numbers are unchanged from B6b (same seeds, same fits).
- [ ] Final message: the contrast panel, the GRAE Fisher-speed summary per coverage, wall time.

## Result (filled in by the receiver)

## Result — codex (implement), 2026-12-06 23:48, exit 0

B6bf passed independent verification. The smoke run finished in **91.19 seconds** and reproduced all 31 B6b Table 2 rows and all 145 saved prediction arrays exactly.

**Table 2 contrast panel at natural coverage.** Estimates, paired 95% confidence intervals, and fold ranges are in degrees. [LaTeX panel](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h2_table2.tex) · [Gap and C1/C2 spreads](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h2_gaps.json)

| Gap | GRAE estimate [95% CI] | Classification | Fold range | AE estimate [95% CI] | Classification | Fold range |
|---|---:|---|---:|---:|---|---:|
| Information | 0.59 [0.20, 0.82] | Closed | [0.59, 0.59] | 1.87 [1.11, 2.39] | Closed | [1.87, 1.87] |
| Ordering | −0.33 [−0.70, 0.03] | Closed | [−0.33, −0.33] | 9.95 [7.56, 12.47] | Open | [9.95, 9.95] |
| Metric | 4.74 [2.75, 6.32] | Unresolved | [4.74, 4.74] | 5.49 [3.83, 6.84] | Unresolved | [5.49, 5.49] |

**GRAE arc-length share versus Fisher-speed share.** Smoke used fold 0 and seed 4840, so each value below is also its minimum and maximum. Cross-fold stability requires the full run. [Per-fit sector shares and summaries](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h5_symmetry.json)

| Coverage | Mean Spearman ρ | Mean slope of log arc share on log Fisher share |
|---|---:|---:|
| Natural | 0.650 | 0.648 |
| Balanced | 0.552 | 0.919 |
| 13:1 | 0.413 | 0.706 |

Only [h2_models_by_readouts.py](/Users/qianxiuqi/Desktop/TGML_Final/experiments/h2_models_by_readouts.py) changed in source. `.venv/bin/python experiments/h2_models_by_readouts.py --smoke` exited 0. `.venv/bin/pytest -q -p no:cacheprovider` passed all 127 repository tests. Seven B6bf acceptance checks passed, including a two-fold margin-crossing test, and the LaTeX panel compiled. No open implementation questions.
_Full log: .agents/handoffs/logs/B6bf-codex-implement-20261206-233549.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24ec9-5dfe-7b83-b414-02a229d9208b_

## Result — codex (review), 2026-12-06 23:50, exit 0

All B6bf acceptance criteria passed. The custom `verifier` ran `.venv/bin/python experiments/h2_models_by_readouts.py --smoke` in **48.72 seconds**. A second run with isolated output directories finished in **67.22 seconds**. Both exited 0 and exactly reproduced all 31 B6b Table 2 rows and all 145 saved arrays.

**Table 2 contrast panel at natural coverage.** Estimates, paired 95% intervals, and fold ranges are in degrees. Both metric-gap intervals cross 5°, leaving both decision rows unresolved. [LaTeX panel](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h2_table2.tex) · [Gap and C1/C2 spreads](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h2_gaps.json)

| Gap | GRAE estimate [95% CI] | Classification | Fold range | AE estimate [95% CI] | Classification | Fold range |
|---|---:|---|---:|---:|---|---:|
| Information | 0.59 [0.20, 0.82] | Closed | [0.59, 0.59] | 1.87 [1.11, 2.39] | Closed | [1.87, 1.87] |
| Ordering | −0.33 [−0.70, 0.03] | Closed | [−0.33, −0.33] | 9.95 [7.56, 12.47] | Open | [9.95, 9.95] |
| Metric | 4.74 [2.75, 6.32] | Unresolved | [4.74, 4.74] | 5.49 [3.83, 6.84] | Unresolved | [5.49, 5.49] |

**GRAE arc-length share versus Fisher-speed share.** Smoke used fold 0 and seed 4840, so each mean below also equals its minimum and maximum. Independent calculations reproduced the Fisher and arc-length shares for all 19 fits to within \(10^{-9}\) absolute error. [Per-fit shares and coverage summaries](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h5_symmetry.json)

| Training coverage | Mean Spearman ρ | Mean slope of log arc share on log Fisher share |
|---|---:|---:|
| Natural | 0.650 | 0.648 |
| Balanced | 0.552 | 0.919 |
| 13:1 | 0.413 | 0.706 |

**Verification and files.** Independent resampling of 20-second blocks reproduced all six intervals. All six gaps and each C1/C2 component contained the required spread fields. Seven acceptance checks passed, including a two-fold margin-crossing case. `.venv/bin/pytest -q -p no:cacheprovider` passed all **127 tests**, and `pdflatex` compiled the panel. Verification regenerated the H2/H5 smoke outputs and Figure 2. Neither verifier edited source, configuration, tests, or the brief.

No implementation findings remain. Stability across folds and seeds on this recording remains for the full run.

VERDICT: pass
_Full log: .agents/handoffs/logs/B6bf-codex-review-20261206-234810.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24ed4-ad11-7641-be15-b4ce77a597c2_
