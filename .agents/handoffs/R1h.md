# R1h: appendix tables report every registered output

Effort: medium

## Goal
Show the registered H3/H5 outputs and the per-bin-width loop nulls that the report text relies on, and label Table 1's Bayes value as a fold mean.

## Context
- Read first: `report/make_tables.py` (Table 1, appendix coverage, budget and bin-width tables), `results/full/h1_table1.json` (`rows`: per `bin_s` and fold, `null_max_filtered`, `p_filtered`, `null_max_unfiltered`, `p_unfiltered`; loop values are identical across folds of one bin width), `results/full/h5_symmetry.json` (`fisher_speed.grae_by_coverage.<coverage>.spearman_rho` mean/min/max, `n_fits`), `results/full/h3_budget.csv` (`labeled_sector_mae_deg`, `unlabeled_sector_mae_deg`, present only at `n_labels=12`).
- Decisions already made (Claude):
  1. **Table 1** (`report_table1.tex`): the row label "Bayesian decoder MAE ($^\circ$)" becomes "Bayesian decoder MAE ($^\circ$), fold mean". Nothing else changes.
  2. **Appendix coverage table** (`report_appendix_coverage.tex`): after the $\gamma$ line, add one `\multicolumn` line per coverage, in the order natural, balanced, 13:1: "Arc-length share vs Fisher speed, GRAE, <coverage>: Spearman $\rho$ mean (range over N fits)" with two decimals, e.g. natural "0.69 (0.46--0.94, 20 fits)".
  3. **Appendix budget table** (`report_appendix_budget.tex`): after the existing rows and before the C3 line, add a `\midrule` and two rows labelled "12, labeled sectors" and "12, unlabeled sectors" with the matching columns (Sup. AE head, Hybrid head, GRAE R0, GRAE R2, Ridge, Bayes), one decimal. Full-run unlabeled row: 29.7, 18.4, 22.2, 35.4, 37.4, 39.1; labeled row: 17.7, 15.1, 20.0, 16.7, 19.8, 18.8.
  4. **Appendix bin-width table** (`report_appendix_binwidth.tex`): the "Loop, filtered" and "Unfiltered" cells become "ratio (null max, $p$)", three decimals as in Table 1, e.g. 400 ms unfiltered "2.621 (1.622, 0.005)".
- Verification scope: inputs are this project's own outputs; check the printed values against the files and that nothing else in these tables changed. Adversarial inputs are out of scope.

## Interfaces
- Unchanged (same output file names).

## Scope
- May change: report/make_tables.py, tests/test_make_tables.py, results/smoke/report_*.tex, results/full/report_*.tex
- Must not change: everything else (in particular report/main.tex and report/make_numbers.py).

## Done when
- [ ] `.venv/bin/python report/make_tables.py --run full` and `--run smoke` succeed and the four tables show the additions above with the stated full-run values; tests cover each addition (skip if full outputs are absent).
- [ ] `.venv/bin/pytest -q` passes.
- [ ] Final message: the new rows as printed.

## Result (filled in by the receiver)

## Result — codex (implement), 2026-12-07 04:34, exit 0

R1h is complete. Both `.venv/bin/python report/make_tables.py --run full` and `--run smoke` succeeded. An independent verifier matched every changed value to its source and reproduced all 16 generated files byte-for-byte. `.venv/bin/pytest -q` passed with **222 tests and 5 warnings**.

### Full-run rows as printed

```text
Bayesian decoder MAE ($^\circ$), fold mean & 10.6

Arc-length share vs Fisher speed, GRAE, natural: Spearman $\rho$ 0.69 (0.46--0.94, 20 fits)
Arc-length share vs Fisher speed, GRAE, balanced: Spearman $\rho$ 0.73 (0.31--0.90, 20 fits)
Arc-length share vs Fisher speed, GRAE, 13:1: Spearman $\rho$ 0.65 (0.31--0.88, 20 fits)
```

| 12-label sector MAE (°) | Sup. AE head | Hybrid head | GRAE R0 | GRAE R2 | Ridge | Bayes |
|---|---:|---:|---:|---:|---:|---:|
| 12, labeled sectors | 17.7 | 15.1 | 20.0 | 16.7 | 19.8 | 18.8 |
| 12, unlabeled sectors | 29.7 | 18.4 | 22.2 | 35.4 | 37.4 | 39.1 |

| Bin (ms) | Supra-Poisson share (%) | Sqrt-count share (%) | Filtered ratio (null max, *p*) | Unfiltered ratio (null max, *p*) |
|---:|---:|---:|---:|---:|
| 200 | 79.6 (78.0–81.5) | 63.9 (60.9–65.2) | 7.808 (1.609, 0.005) | 1.126 (1.505, 0.184) |
| 400 | 79.1 (77.5–81.4) | 69.8 (66.8–71.0) | 10.864 (1.827, 0.005) | 2.621 (1.622, 0.005) |
| 1000 | 78.4 (74.7–81.3) | 74.2 (70.5–76.3) | 11.764 (1.821, 0.005) | 4.324 (1.338, 0.005) |

**Files changed** were [make_tables.py](/Users/qianxiuqi/Desktop/TGML_Final/report/make_tables.py), [test_make_tables.py](/Users/qianxiuqi/Desktop/TGML_Final/tests/test_make_tables.py), and the four requested `.tex` snippets in each of `results/full/` and `results/smoke/`. Changes are uncommitted. No open questions.
_Full log: .agents/handoffs/logs/R1h-codex-implement-20261207-043233.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24fd9-0b9b-7f13-aa35-73d30cf19bbe_

## Result — codex (review), 2026-12-07 04:35, exit 0

R1h passed verification with no findings. Both `.venv/bin/python report/make_tables.py --run full` and `--run smoke` succeeded. They reproduced all 16 table snippets byte-for-byte. Comparison with the pre-implementation copies showed only the requested changes. `.venv/bin/pytest -q` returned **222 passed, 5 warnings**, including passing tests for all four additions.

The five full-run Bayesian MAEs averaged 10.6250°, which prints as 10.6°. The H3 rows matched the budget CSV in all six model columns. Each loop ratio, null maximum, and *p*-value matched its bin width and filter condition. The independent verifier also reproduced the Fisher correlations from sector ranks for all 60 full-run fits and all three smoke fits.

**Full-run rows as printed**

```tex
Bayesian decoder MAE ($^\circ$), fold mean & 10.6 \\

\multicolumn{7}{@{}l@{}}{Arc-length share vs Fisher speed, GRAE, natural: Spearman $\rho$ 0.69 (0.46--0.94, 20 fits)} \\
\multicolumn{7}{@{}l@{}}{Arc-length share vs Fisher speed, GRAE, balanced: Spearman $\rho$ 0.73 (0.31--0.90, 20 fits)} \\
\multicolumn{7}{@{}l@{}}{Arc-length share vs Fisher speed, GRAE, 13:1: Spearman $\rho$ 0.65 (0.31--0.88, 20 fits)} \\

12, labeled sectors & 17.7 & 15.1 & 20.0 & 16.7 & 19.8 & 18.8 \\
12, unlabeled sectors & 29.7 & 18.4 & 22.2 & 35.4 & 37.4 & 39.1 \\

200 & 79.6 (78.0--81.5) & 63.9 (60.9--65.2) & 7.808 (1.609, 0.005) & 1.126 (1.505, 0.184) \\
400 & 79.1 (77.5--81.4) & 69.8 (66.8--71.0) & 10.864 (1.827, 0.005) & 2.621 (1.622, 0.005) \\
1000 & 78.4 (74.7--81.3) & 74.2 (70.5--76.3) & 11.764 (1.821, 0.005) & 4.324 (1.338, 0.005) \\
```

The verification made no file-content changes. A concurrent edit to [main.tex](/Users/qianxiuqi/Desktop/TGML_Final/report/main.tex) occurred during the review. All R1h file hashes remained stable. No open questions.

VERDICT: pass
_Full log: .agents/handoffs/logs/R1h-codex-review-20261207-043400.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24fda-5cb9-7f92-9597-a7be8614928f_
