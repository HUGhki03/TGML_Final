# B6df: fix H4 titration — guarded source bins, training-only unit subsets, fold/seed spread

Effort: xhigh

## Goal
Fix the three findings of the B6d verifier (see `B6d.md`, "Result — codex (review)").

## Context
- Read first: `AGENTS.md`, `.agents/skills/tgml-methods/SKILL.md` (Nuisance), `.agents/handoffs/B6d.md` (brief and results), `docs/proposal.md` "Nuisance operations (H4)", `experiments/common.py` (`prepare`, `paired_pooled`, `contrast_spread`).
- Decisions already made (Claude):
  1. **Source bins must be training bins.** A candidate training window is eligible only if its own row and, for the decoy lag and for every scrambled lag, its source row all lie in the fold's eligible training rows (`ctx.folds[k].train_idx`, which already excludes test blocks and 20 s guards). Build that eligible set once per fold, pass it to `common.prepare` through a fold whose `train_idx` is restricted (`dataclasses.replace`), and draw the 720 training windows once per (fold, seed) so every dose, including dose 0 and untuned, trains on the same windows. Record the eligible count per fold in the JSON.
  2. **Unit subsets from training data only.** Preferred directions for the decoy subsets are estimated per fold from that fold's eligible training windows (same estimator as now), and the nested subsets are drawn per fold with the same rule and fixed seed. Record the subset unit IDs per fold and how many differ from the all-data subset. This replaces "drawn once" by "drawn once per fold"; the report states it.
  3. **Fold and seed spread.** For B at every dose use `common.contrast_spread(pred_store, ("grae", "knn"), ("hybrid", "knn"), margins=(5.0,))`. For C4, compute per-fold C4 = B_decoy31(fold) − B_scrambled(fold) from the `by_fold` values (same for `by_seed`), and flag `unstable` when folds fall on both sides of 5°. Store all of it in `h4_titration.json` beside the pooled intervals; add the fold range to the CSV.
- Every paired contrast still goes through `common.paired_pooled`.

## Interfaces
- Consumes: `experiments.common` (`setup`, `prepare`, `fit_arms`, `score_code`, `paired_pooled`, `contrast_spread`), `tgml.*`.
- Produces: same files as B6d (`results/<smoke|full>/h4_titration.{csv,json}`, `contrasts.json` "C4", `contrasts_holm.json`, `h4_predictions.npz`, `figures/<..>/fig4_titration.{pdf,png}`), with the spread, eligibility counts and per-fold subsets added.

## Scope
- May change: experiments/h4_titration.py
- Must not change: everything else.

## Done when
- [ ] `.venv/bin/python experiments/h4_titration.py --smoke` exits 0 in under 10 minutes.
- [ ] The JSON shows, for smoke fold 0: zero training rows whose decoy or scrambled source row lies outside `train_idx`; the eligible count; the per-fold subset IDs; spread entries for every B and for C4.
- [ ] Final message: the dose table before/after the fix, C4 with interval and spread, eligible counts, subset differences.

## Result (filled in by the receiver)

## Result — codex (implement), 2026-12-06 23:40, exit 0

**B6df passed smoke verification.** Fold 0 used the same 720 training windows at every dose, with **zero decoy or scrambled source violations**. Corrected C4 was **26.615° [22.292°, 29.853°]**, down from 31.080° [25.141°, 35.589°]. An independent verifier reproduced the interval and all 50 prediction arrays.

**The five-fold run is blocked.** Folds 0–4 have **1,125, 926, 504, 460, and 484** eligible windows, respectively. The full command stopped before fitting because folds 2–4 cannot supply the required 720 distinct windows. Claude and the author need to resolve that design conflict.

### Smoke dose table

B is the sector-balanced kNN error of GRAE minus hybrid, in degrees. Brackets give paired 95% block-bootstrap intervals.

| Dose | ρ before → after | B before [95% CI] | B after [95% CI] |
|---|---:|---:|---:|
| Baseline | 0.000 → 0.000 | 0.43 [0.06, 0.64] | 0.49 [0.23, 0.76] |
| Untuned, 18 units | 0.213 → 0.213 | 0.16 [−0.32, 0.50] | 0.41 [−0.05, 0.89] |
| Decoy, 16 units | 0.524 → 0.498 | 4.00 [2.59, 5.41] | 0.04 [−0.43, 0.55] |
| Decoy, 31 units | 0.994 → 0.994 | 31.75 [25.98, 36.46] | 27.70 [23.50, 30.32] |
| Scrambled, 31 units | 1.001 → 1.001 | 0.67 [−0.02, 1.30] | 1.08 [0.29, 1.69] |

Training-only selection replaced **6 of 16** fold-0 decoy units and **0 of 31** at full dose. The corrected 16-unit subset added IDs 6, 8, 9, 15, 24, and 30 and removed 4, 12, 16, 17, 18, and 22.

Fold 0 and seed 4840 each gave C4 of 26.615°. The smoke fold range was [26.615°, 26.615°], with `unstable=false`. A separate two-fold smoke check exercised the stability flag. C4 ranged from 24.916° to 26.615°, while the 16-unit B ranged from 0.044° to 5.594° and was flagged unstable. For multi-fold summaries, ρ averages the fold-specific doses, and the partial-dose persistence diagram uses the lowest selected fold.

**Files and checks.** The only source edit was [h4_titration.py](/Users/qianxiuqi/Desktop/TGML_Final/experiments/h4_titration.py). The smoke command `.venv/bin/python experiments/h4_titration.py --smoke` exited 0 in **11.61 s** for 15 fits. Five temporary regression tests failed before the fix and passed afterward. `.venv/bin/pytest -q -p no:cacheprovider` passed **127 tests**. [Dose CSV](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h4_titration.csv) · [JSON diagnostics](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h4_titration.json) · [Figure 4](/Users/qianxiuqi/Desktop/TGML_Final/figures/smoke/fig4_titration.pdf)
_Full log: .agents/handoffs/logs/B6df-codex-implement-20261206-233549.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24ec9-5dfe-7fb2-84ee-d04fd979b05c_

## Result — codex (review), 2026-12-06 23:43, exit 0

**All three B6df fixes passed smoke verification. The five-fold H4 run remains blocked.** The corrected smoke C4 was **26.615° [22.292°, 29.853°]**, down from **31.080° [25.141°, 35.589°]**. The delegated `verifier` and I independently reproduced the corrected interval from the archived predictions.

1. **Full-run feasibility.** Folds 0–4 have **1,125, 926, 504, 460, and 484** eligible windows. The full command correctly exited before fitting because folds 2–4 cannot supply 720 distinct rows. The open decision for the author is whether shifted spikes may come from untracked bins inside guarded training periods, while targets remain tracked. That amendment would leave at least **2,867** candidates in every fold and requires approval. [experiments/h4_titration.py:183](/Users/qianxiuqi/Desktop/TGML_Final/experiments/h4_titration.py:183)
2. **Lag-correlation scope.** The reported maximum |r| of **0.0353** passes the 0.05 threshold across the session. The corresponding maxima were **0.0840** on the sampled training rows and **0.2301** on the 1,731 observed fold-0 test pairs. Label the reported check *session-wide* so readers can distinguish it from the correlations in the windows used for fitting and scoring. [experiments/h4_titration.py:208](/Users/qianxiuqi/Desktop/TGML_Final/experiments/h4_titration.py:208)

**Smoke dose table.** B is the sector-balanced kNN error of GRAE minus hybrid, in degrees. Brackets give paired 95% block-bootstrap intervals.

| Dose | ρ before → after | B before [95% CI] | B after [95% CI] |
|---|---:|---:|---:|
| Baseline | 0 → 0 | 0.43 [0.06, 0.64] | 0.49 [0.23, 0.76] |
| Untuned, 18 units | 0.213 → 0.213 | 0.16 [−0.32, 0.50] | 0.41 [−0.05, 0.89] |
| Decoy, 16 units | 0.524 → 0.498 | 4.00 [2.59, 5.41] | 0.04 [−0.43, 0.55] |
| Decoy, 31 units | 0.994 → 0.994 | 31.75 [25.98, 36.46] | 27.70 [23.50, 30.32] |
| Scrambled, 31 units | 1.001 → 1.001 | 0.67 [−0.02, 1.30] | 1.08 [0.29, 1.69] |

Every dose used the same **720 distinct training rows**, with **zero decoy or scrambled source violations**. Training-only selection replaced six of the 16 decoy units, adding IDs 6, 8, 9, 15, 24, and 30 and removing 4, 12, 16, 17, 18, and 22. All 31 full-dose IDs matched. [JSON diagnostics](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h4_titration.json)

Fold 0 and seed 4840 each gave C4 of **26.615°**, yielding a smoke fold range of **[26.615°, 26.615°]** and `unstable=false`. A separate two-fold, two-seed diagnostic reproduced every B and C4 spread from the predictions. A controlled example also confirmed that C4 flags folds on opposite sides of 5°.

**Commands and files.** `.venv/bin/python experiments/h4_titration.py --smoke` exited 0 in **13.73 s** for 15 fits. All 50 archived arrays matched across reruns. `.venv/bin/pytest -q -p no:cacheprovider` passed **127 tests**. Verification regenerated the smoke tables, JSON, predictions, contrasts, and Figure 4. Source, config, and test fingerprints matched before and after. [Dose CSV](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h4_titration.csv) · [Figure 4](/Users/qianxiuqi/Desktop/TGML_Final/figures/smoke/fig4_titration.pdf)

VERDICT: pass-with-notes
_Full log: .agents/handoffs/logs/B6df-codex-review-20261206-234033.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24ecd-b632-7e13-9cc9-d7e625d4f3f2_
