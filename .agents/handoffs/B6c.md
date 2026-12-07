# B6c: experiments/h3_label_budget.py — Fig. 3, contrast C3

Effort: high

## Goal
H3: does the PHATE geometry term reduce the labels a supervised encoder
needs? Error against number of labels for the supervised AE and the hybrid
(each read by its own angle head), GRAE read again with the same labels,
and the ridge and Bayesian decoders on the same labeled windows.

## Context
- Read first: `AGENTS.md`, `.agents/skills/tgml-methods/SKILL.md`,
  `docs/proposal.md` "H3 Label budget", `experiments/common.py` (B6),
  `tgml.stats.two_level_bootstrap`.
- Decisions already made:
  - Every paired contrast uses `experiments.common.paired_pooled(pred_store, (model_a, readout_a), (model_b, readout_b))`, which returns `(err_a, err_b, theta, t)` for `tgml.stats.paired_block_bootstrap` and raises if the two conditions were scored on different windows.
  - Natural coverage. Budgets from `cfg["label_budget"]["n_labels"]`
    (smoke: 12 and 720). At 12 labels the labeled set is redrawn
    `redraws_at_12` times per fold (smoke: 2); other budgets once.
  - `sup` and `hybrid` are retrained at every budget/draw (same 720 windows,
    same PHATE reference as GRAE); GRAE is trained once per fold/seed
    (label-free) and only read out again (knn and rigid) with each labeled
    set.
  - C3 at 12 labels: hybrid(head) vs sup(head), `two_level_bootstrap` over
    draws and 20 s blocks; prediction: hybrid better by > 5°. Store raw
    p-value as "C3" in `results/<..>/contrasts.json` (merge, do not
    overwrite other keys).
  - At 12 labels, report error separately for sectors that held a label and
    sectors that did not.
- Smoke: fold 0, one seed.

## Interfaces
- Consumes: `experiments.common` (B6), `tgml.*` (B1–B5).
- Produces: `results/<smoke|full>/h3_budget.{csv,json}`, `contrasts.json`
  ("C3" merged in), `h3_predictions.npz`; `figures/<..>/fig3_label_budget.{pdf,png}`
  (x: labels, log scale; y: error in degrees; lines: sup(head),
  hybrid(head), GRAE(knn), GRAE(rigid), ridge, Bayes; intervals as bands;
  dashed line at chance).

## Scope
- May change: experiments/h3_label_budget.py
- Must not change: everything else (merge into contrasts.json with a
  read-modify-write; tolerate the file not existing yet).

## Done when
- [ ] `.venv/bin/python experiments/h3_label_budget.py --smoke` exits 0 in under 10 minutes and writes every file above.
- [ ] Final message: the smoke error table (budget × method), the C3 interval, labeled vs unlabeled sector errors at 12 labels, wall time per fit.

## Result (filled in by the receiver)

## Result — codex (implement), 2026-12-06 23:21, exit 0

Implemented B6c in [h3_label_budget.py](/Users/qianxiuqi/Desktop/TGML_Final/experiments/h3_label_budget.py). The smoke command exited 0 in **51.7 seconds** and wrote all requested artifacts. This was the only source file changed. No commit was made.

**C3 at 12 labels.** The hybrid reduced sector-balanced circular MAE by **5.52°** relative to the supervised AE. The paired 95% interval was **1.59° to 9.78°**, spanning the prespecified 5° margin. The raw one-sided **p = 0.285** was saved in [contrasts.json](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/contrasts.json). The smoke run used fold 0, one seed, two label draws, and 1,840 held-out windows.

| Sector-balanced circular MAE (°) | Supervised AE (head) | Hybrid (head) | GRAE (kNN) | GRAE (rigid) | Ridge | Bayes |
|---|---:|---:|---:|---:|---:|---:|
| 12 labels | 22.11 | 16.60 | 21.87 | 16.80 | 27.06 | 22.10 |
| 720 labels | 11.35 | 11.53 | 11.91 | 16.32 | 13.80 | 10.83 |
| 12 labels, sectors with a label | 21.16 | 14.89 | 16.80 | 15.79 | 25.94 | 19.73 |
| 12 labels, sectors without a label | 29.85 | 19.62 | 31.76 | 17.02 | 32.01 | 27.50 |

Each 12-label draw covered 8 of 12 sectors. The sector breakdown uses each draw’s own labeled sectors. [Results CSV](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h3_budget.csv) · [Figure 3](/Users/qianxiuqi/Desktop/TGML_Final/figures/smoke/fig3_label_budget.pdf)

**Wall time per fit.** PHATE took 1.04 s and GRAE took 1.05 s, each fitted once.

| Fit time (s) | 12 labels, draw 1 | 12 labels, draw 2 | 720 labels |
|---|---:|---:|---:|
| Supervised AE | 0.344 | 0.337 | 0.317 |
| Hybrid | 0.349 | 0.350 | 0.302 |
| Ridge | 0.0006 | 0.0005 | 0.0006 |
| Bayes | 23.43 | 14.40 | 6.52 |

**Verification.** `.venv/bin/python experiments/h3_label_budget.py --smoke` produced the table, figure, predictions, and contrast. `.venv/bin/pytest -q` passed all 120 repository tests. Two additional tests written in `/private/tmp` passed, reconstructing the table and C3 from saved predictions and confirming that the merge preserved an existing contrast key.

**Open questions.** None for implementation. The full-run H3 result remains pending.
_Full log: .agents/handoffs/logs/B6c-codex-implement-20261206-231833.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24eb9-8f51-77c0-9ccb-b79db6ce1759_

## Result — codex (review), 2026-12-06 23:26, exit 0

Both smoke reruns reproduced **C3 = 5.52°** lower error for the hybrid at 12 labels. The paired 95% interval was **1.59° to 9.78°**, with raw **p = 0.285**. The interval spans the prespecified 5° margin.

### Findings

1. [experiments/h3_label_budget.py:143](/Users/qianxiuqi/Desktop/TGML_Final/experiments/h3_label_budget.py:143) saves pooled intervals without the required fold and seed estimates. In a two-fold check, effects of 2.5° and 9.5° produced a pooled 6.0° with no indication that the folds disagreed about the margin. Compute estimates by fold and seed from the existing predictions, include them beside each interval, and flag C3 when folds fall on opposite sides of 5°. [Proposal requirement](/Users/qianxiuqi/Desktop/TGML_Final/docs/proposal.md:192)
2. [experiments/h3_label_budget.py:221](/Users/qianxiuqi/Desktop/TGML_Final/experiments/h3_label_budget.py:221) selects the first budget inside ±5° using direct floating-point comparisons. An exact 5° test across all 12 sectors produced an upper endpoint of `4.999999999999994°` and incorrectly qualified. Apply `classify_gap` to both the interval and its sign reversal, requiring both to be closed. The observed smoke bracket of 12–720 labels is unaffected.

### Smoke results

| Sector-balanced circular MAE (°) | Supervised AE head | Hybrid head | GRAE kNN | GRAE rigid | Ridge | Bayes |
|---|---:|---:|---:|---:|---:|---:|
| 12 labels | 22.11 | 16.60 | 21.87 | 16.80 | 27.06 | 22.10 |
| 720 labels | 11.35 | 11.53 | 11.91 | 16.32 | 13.80 | 10.83 |
| 12 labels, sectors with a label | 21.16 | 14.89 | 16.80 | 15.79 | 25.94 | 19.73 |
| 12 labels, sectors without a label | 29.85 | 19.62 | 31.76 | 17.02 | 32.01 | 27.50 |

Each 12-label draw covered 8 of 12 sectors. An independent NumPy calculation reproduced every table entry and the C3 interval from 1,840 held-out windows, using 200 bootstrap replicates over two draws and 20 occupied time blocks. All six 720-label prediction arrays matched H2 exactly.

| Wall time per fit (s), latest rerun | 12 labels, draw 1 | 12 labels, draw 2 | 720 labels |
|---|---:|---:|---:|
| Supervised AE | 0.367 | 0.380 | 0.389 |
| Hybrid | 0.443 | 0.418 | 0.395 |
| Ridge | 0.00073 | 0.00122 | 0.00095 |
| Bayes | 36.70 | 51.48 | 19.22 |

PHATE took 1.19 s and GRAE took 0.98 s, each fitted once.

**Commands and files.** `.venv/bin/python experiments/h3_label_budget.py --smoke` exited 0 in 102.92 s for the custom verifier and 115.73 s on the second rerun. Both wrote every requested artifact. The CSV and prediction archive retained their original hashes, and the contrast merge preserved C1, C2 and C4. `.venv/bin/pytest -q -p no:cacheprovider` passed all 121 tests. Verification changed only generated smoke outputs and caches. [Results CSV](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h3_budget.csv) · [Figure 3](/Users/qianxiuqi/Desktop/TGML_Final/figures/smoke/fig3_label_budget.pdf)

**Open items.** Fold and seed reporting and the equivalence-boundary check remain open before full-run interpretation.

VERDICT: pass-with-notes
_Full log: .agents/handoffs/logs/B6c-codex-review-20261206-232146.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24ebc-825c-7382-ac55-915142b087d1_
