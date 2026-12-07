# B6cf: H3 follow-up — fold/seed spread and the ±5° bracket check

Effort: high

## Goal
Close the B6c verifier notes (see `B6c.md`, "Result — codex (review)").

## Context
- Read first: `AGENTS.md`, `.agents/skills/tgml-methods/SKILL.md`, `.agents/handoffs/B6c.md` (brief and results), `docs/proposal.md` "H3 Label budget" and "Evaluation" (Inference).
- Decisions already made (Claude):
  1. **Spread.** For the supervised-AE-head minus hybrid-head contrast at every budget, report `by_fold`, `by_seed`, `fold_range` and `unstable` with the definitions of `common.contrast_spread` (margins (−5, 5); for C3 at 12 labels, margin 5). At 12 labels several redraws share one (fold, seed): average errors over draws per window first, then compute the per-fold and per-seed estimates exactly as `contrast_spread` does (or call it on draw-averaged rows). Store next to each interval in `h3_budget.json`, add the fold range to the CSV, and flag C3 when folds fall on both sides of 5°.
  2. **Bracket check.** A budget counts as "inside ±5°" only if `tgml.stats.classify_gap(lo, hi)` and `classify_gap(-hi, -lo)` are both `"closed"`; never compare floats to ±5 directly. Add a unit test-like assertion in the script's self-check: the exact-5° interval from the verifier's note must not qualify.
  3. **Bayes cost.** Report the Bayesian decoder's time per fit by budget, and the projected Bayes time of the full H3 run (5 folds, redraws as configured), so Claude can decide on caching before the full run.

## Interfaces
- Consumes: `experiments.common` (`paired_pooled`, `contrast_spread`), `tgml.stats` (`classify_gap`, `two_level_bootstrap`, `sb_mae_from_errors`).
- Produces: same files as B6c, with spread entries in `h3_budget.json` and the CSV.

## Scope
- May change: experiments/h3_label_budget.py
- Must not change: everything else.

## Done when
- [ ] `.venv/bin/python experiments/h3_label_budget.py --smoke` exits 0 in under 10 minutes.
- [ ] `h3_budget.json` has spread entries for every budget and for C3; the bracket uses `classify_gap` both ways.
- [ ] Smoke error values are unchanged from B6c.
- [ ] Final message: the budget table with spread, the C3 entry, Bayes time per fit and the projected full-run Bayes time.

## Result (filled in by the receiver)

## Result — codex (implement), 2026-12-06 23:40, exit 0

B6cf is implemented. The first smoke budget whose 95% interval falls strictly inside ±5° is **720 labels**, giving a **12–720 label bracket**. The two-sided `classify_gap` check rejects the verifier’s rounded 5° endpoint in either direction. All B6c smoke errors and intervals matched exactly, and the prediction archive retained its SHA-256 hash.

**C3 at 12 labels.** The hybrid reduced sector-balanced circular MAE by **5.52°** relative to the supervised AE. The paired 95% interval was **1.59° to 9.78°**, with raw one-sided **p = 0.285** against the +5° margin. Fold 0 and seed index 0 each gave **5.52°** after averaging the two redraws per window. The stored `unstable` flag is `false`. Smoke used one fold and one seed, so cross-fold stability remains untested.

| Labels | Sup head | Hybrid head | GRAE kNN | GRAE rigid | Ridge | Bayes | Sup − hybrid, 95% CI | Fold range | Seed 0 | Unstable |
|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---|
| 12 | 22.11° | 16.60° | 21.87° | 16.80° | 27.06° | 22.10° | 5.52° [1.59, 9.78] | [5.52, 5.52]° | 5.52° | No |
| 720 | 11.35° | 11.53° | 11.91° | 16.32° | 13.80° | 10.83° | −0.18° [−0.38, 0.16] | [−0.18, −0.18]° | −0.18° | No |

**Bayes cost.** The projected serial fitting time is **56.8 minutes** for 260 uncached fits across five folds and four seeds. The 48- and 180-label measurements came from timing-only fits on the same training fold. Three Poisson optimizer calls reached their iteration limit.

| Labels | Measured seconds per fit | Mean seconds | Full-run fits |
|---:|---|---:|---:|
| 12 | 9.85, 8.15 | 9.00 | 200 |
| 48 | 20.47 | 20.47 | 20 |
| 180 | 50.06 | 50.06 | 20 |
| 720 | 9.86 | 9.86 | 20 |

**Files and verification.** The only source file changed was [h3_label_budget.py](/Users/qianxiuqi/Desktop/TGML_Final/experiments/h3_label_budget.py). The script regenerated the smoke artifacts, including the [budget CSV](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h3_budget.csv) and [JSON with spread and timings](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h3_budget.json).

- `.venv/bin/python experiments/h3_label_budget.py --smoke` exited 0 in **105.7 seconds**.
- `.venv/bin/pytest -q -p no:cacheprovider` passed **127 tests**. Three additional targeted regressions passed, including the two-fold case that must flag instability.

**Open decision.** Whether to cache Bayes fits before the full run.
_Full log: .agents/handoffs/logs/B6cf-codex-implement-20261206-233549.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24ec9-5dfd-7c33-9d6d-9a1c4719235c_

## Result — codex (review), 2026-12-06 23:48, exit 0

**One finding.** With synthetic fold effects of exactly 5° and 7°, duplicating an identical label draw changed C3’s `unstable` flag from `true` to `false`. Converting draw-averaged errors back to angles moved the first estimate from `4.9999999999999964°` to `5.0000000000000036°`. The smallest fix is to use the existing `classify_gap` tolerance in the inclusive fold-range check. This affects exact-margin stability reporting. Both smoke classifications and the 12–720 label bracket reproduced. [h3_label_budget.py:180](/Users/qianxiuqi/Desktop/TGML_Final/experiments/h3_label_budget.py:180) · [common.py:492](/Users/qianxiuqi/Desktop/TGML_Final/experiments/common.py:492)

**Smoke results.** All errors and spreads are in degrees. The contrast is supervised AE head minus hybrid head.

| Labels | Sup head | Hybrid head | GRAE kNN | GRAE rigid | Ridge | Bayes | Contrast [95% CI] | Fold range | Seed 0 | Unstable |
|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---|
| 12 | 22.11 | 16.60 | 21.87 | 16.80 | 27.06 | 22.10 | 5.52 [1.59, 9.78] | [5.52, 5.52] | 5.52 | false |
| 720 | 11.35 | 11.53 | 11.91 | 16.32 | 13.80 | 10.83 | −0.18 [−0.38, 0.16] | [−0.18, −0.18] | −0.18 | false |

C3 at 12 labels spans the +5° margin, with raw one-sided **p = 0.285** and Holm-adjusted **p = 0.570**. Smoke used one fold and one seed, so cross-fold stability remains unmeasured. At 720 labels the interval first fell inside ±5°. The bracket check rejected rounded ties at both endpoints. [Budget CSV](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h3_budget.csv) · [Bracket check](/Users/qianxiuqi/Desktop/TGML_Final/experiments/h3_label_budget.py:273)

**Bayes fitting cost.** The two verification runs gave materially different wall times. The 48- and 180-label entries came from timing-only fits on fold 0.

| Labels | First run, seconds per fit | Second run, seconds per fit | Full-run fits |
|---:|---:|---:|---:|
| 12 | 110.90, 89.82 | 21.06, 10.69 | 200 |
| 48 | 79.17 | 15.41 | 20 |
| 180 | 27.54 | 11.13 | 20 |
| 720 | 54.84 | 6.35 | 20 |

The projected serial cost for **260 uncached fits** was **6.47 hours** on the first run and **63.9 minutes** on the second. Both runs emitted three Poisson optimizer iteration-limit warnings. Caching before the full run remains an open decision.

**Commands and files.** The custom verifier and I each ran `.venv/bin/python experiments/h3_label_budget.py --smoke`. Both exited 0, in **370.39 s** and **73.29 s**. All B6c scores, subgroup errors, and intervals matched exactly. An independent NumPy calculation reproduced both contrast intervals from 1,840 windows and 20 occupied time blocks. Targeted pytest checks passed **43 tests**. Only the generated budget JSON and Figure 3 PDF changed in content. The prediction archive retained its B6c SHA-256. [Budget JSON](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h3_budget.json) · [Figure 3](/Users/qianxiuqi/Desktop/TGML_Final/figures/smoke/fig3_label_budget.pdf)

VERDICT: pass-with-notes
_Full log: .agents/handoffs/logs/B6cf-codex-review-20261206-234047.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24ecd-e9df-7592-bf31-3b27e8e159bd_
