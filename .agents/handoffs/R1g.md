# R1g: table fixes from the statistical review of the full run

Effort: high

## Goal
Fix four presentation errors in `report/make_tables.py` that the stats review found in the full-run tables, so each table cell says what its JSON source means.

## Context
- Read first: `report/make_tables.py`, `results/full/report_table2.tex`, `report_contrasts.tex`, `report_appendix_titration.tex`, `report_table1.tex`, and the sources `results/full/h2_table2.json` (the `shifted` row), `h4_titration.json` (per-arm following shares, e.g. `grae_share_following`), `h3_budget.json` (`C3`), `h2_gaps.json`, `contrasts_holm.json`; `docs/proposal.md` lines 154–175 (falsification wording) and 196–210 (decision rule).
- Decisions already made (Claude):
  1. **C1–C4 readings are three-way.** "supported" if Holm p < 0.05 in the registered direction; "falsified" if the 95% interval lies entirely on the other side of the margin (C1: entirely above +5; C2: G_O interval entirely above +5 or G_M interval entirely below +5; C3 and C4: entirely below +5); otherwise "unresolved". Append "; unstable" when that contrast's own `unstable` flag is true. On the full run C3 must read "unresolved".
  2. **Time-shifted labels** go in the R2 kNN column of `report_table2.tex` (the H2 JSON stores it under `knn`), not Head. Same in `report_appendix_coverage.tex`.
  3. **Following share in `report_appendix_titration.tex`** is GRAE's share of fits whose code follows the decoy (label-free arm; e.g. 60% at k = 31 in the full run), column header "GRAE fits following decoy (%)". If the JSON also has the hybrid's share, add it as a second column; do not pool arms.
  4. **p-values in `report_contrasts.tex`**: print raw and Holm p only for the C1–C4 rows; gap rows (GRAE G_O, G_M and AE G_I, G_O, G_M) show `--`, since gaps are read by their interval.
  5. In `report_table1.tex` and `report_appendix_binwidth.tex`, label the parenthesised supra-Poisson range as the fold range in the row label ("…(\%), mean (fold range)").
- Regenerate both runs' tables after the fix.

## Interfaces
- Unchanged.

## Scope
- May change: report/make_tables.py, tests/test_make_tables.py, results/smoke/report_*.tex, results/full/report_*.tex
- Must not change: everything else.

## Done when
- [ ] `.venv/bin/python report/make_tables.py --run full` and `--run smoke` exit 0.
- [ ] Tests cover the three-way reading (one case each), the shifted-control column, GRAE-only following share, and `--` p-values on gap rows; full suite passes.
- [ ] Final message: the full-run `report_contrasts.tex` and `report_appendix_titration.tex` as text.

## Result (filled in by the receiver)

## Result — codex (implement), 2026-12-07 04:08, exit 0

R1g is complete. Full-run C3 reads **unresolved**. Its 95% interval of 4.6°–7.4° crosses the 5° margin, and its Holm-adjusted p-value is 0.108. At 31 decoy units, the corrected table reports **60% of GRAE fits (12/20)** and **0% of hybrid fits (0/20)**.

### Full-run `report_contrasts.tex`

```tex
\begingroup\footnotesize\setlength{\tabcolsep}{2.5pt}%
\begin{tabular}{@{}llrrrrp{54pt}@{}}\toprule
Quantity & Definition & Estimate [95\% CI] ($^\circ$) & Fold range ($^\circ$) & $p$ raw & $p$ Holm & Reading \\
\midrule
GRAE $G_I$ (C1) & R2 $-$ sup. R2 & 0.5 [0.3, 0.6] & 0.2--0.9 & $<$0.001 & $<$0.001 & closed; C1 supported \\
GRAE $G_O$ & R1 $-$ R2 & 1.8 [1.3, 2.2] & 0.4--3.9 & -- & -- & closed \\
GRAE $G_M$ & R0 $-$ R1 & 6.4 [5.5, 7.4] & 3.4--10.3 & -- & -- & open, unstable \\
C2 & $G_O<5,\,G_M>5$ & -- & -- & 0.001 & 0.002 & supported; unstable \\
C3 & Sup. $-$ hybrid head, 12 & 5.9 [4.6, 7.4] & 5.0--6.2 & 0.108 & 0.108 & unresolved \\
C4 & $B_{\rm decoy}-B_{\rm scr}$, $\rho=1$ & 18.6 [16.9, 20.1] & 12.7--21.7 & $<$0.001 & $<$0.001 & supported \\
\midrule
AE $G_I$ & R2 $-$ sup. R2 & 2.1 [1.7, 2.6] & 1.0--2.6 & -- & -- & closed \\
AE $G_O$ & R1 $-$ R2 & 14.8 [13.4, 16.2] & 8.8--19.8 & -- & -- & open \\
AE $G_M$ & R0 $-$ R1 & 13.2 [11.9, 14.4] & 8.9--16.5 & -- & -- & open \\
\bottomrule
\end{tabular}\endgroup%
```

### Full-run `report_appendix_titration.tex`

```tex
\begingroup\footnotesize\setlength{\tabcolsep}{2.5pt}%
\begin{tabular}{@{}lrrp{92pt}p{92pt}@{}}\toprule
Added units & $\rho$ & $B$ [95\% CI] ($^\circ$) & GRAE fits following decoy (\%) & Hybrid fits following decoy (\%) \\
\midrule
Untuned (18) & 0.213 & 0.3 [0.1, 0.5] & 0.0 & 0.0 \\
Decoy ($k=16$) & 0.558 & 7.4 [6.2, 8.8] & 0.0 & 0.0 \\
Decoy ($k=24$) & 0.803 & 19.2 [17.9, 20.7] & 5.0 & 0.0 \\
Decoy ($k=31$) & 0.994 & 24.3 [22.8, 25.7] & 60.0 & 0.0 \\
Scrambled (31) & 1.001 & 5.7 [5.0, 6.4] & 0.0 & 0.0 \\
\bottomrule
\end{tabular}\endgroup%
```

### Implementation and verification

- **Files changed.** [make_tables.py](/Users/qianxiuqi/Desktop/TGML_Final/report/make_tables.py), [test_make_tables.py](/Users/qianxiuqi/Desktop/TGML_Final/tests/test_make_tables.py), and six snippets in each run under `results/{full,smoke}`: `report_table1.tex`, `report_table2.tex`, `report_contrasts.tex`, `report_appendix_coverage.tex`, `report_appendix_titration.tex`, and `report_appendix_binwidth.tex`. The coverage appendix now includes shifted-label R2 scores for balanced and 13:1 coverage. Changes are uncommitted.
- **Generation.** `.venv/bin/python report/make_tables.py --run full` and its `--run smoke` counterpart both exited 0. An independent verifier reproduced all 16 generated snippets byte-for-byte and checked the decoy shares against individual fit records.
- **Tests.** `.venv/bin/pytest -q tests/test_make_tables.py` passed all 23 tests. The standalone `pytest` launcher encountered three `slides` import failures in the full suite. Running `.venv/bin/python -m pytest -q` from the project root passed **all 196 tests**, with five warnings.
- **Open questions.** None.
_Full log: .agents/handoffs/logs/R1g-codex-implement-20261207-040536.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24fc0-5c7c-7c03-aacb-090203541c62_

## Result — codex (review), 2026-12-07 04:11, exit 0

**All R1g table checks passed.** Full-run C3 is **unresolved**. Its 95% interval of 4.6°–7.4° crosses the 5° margin, and its independently recomputed Holm-adjusted p-value is 0.1078. At 31 decoy units, comparing each fit’s decoy and matched head-direction errors reproduced **12/20 GRAE fits (60%)** and **0/20 hybrid fits (0%)**. The shifted controls appear under R2 kNN in both tables, all five gap-only rows show `--` for both p-values, and both supra-Poisson summaries identify the fold range.

**One finding outside R1g.** The standalone `.venv/bin/pytest` launcher fails three slide tests because its configured import path omits the repository root. Running `.venv/bin/python -m pytest -q` from the root passed all 199 tests. Adding `"."` to pytest’s `pythonpath` is the smallest configuration fix for the standalone launcher. [pyproject.toml:21](/Users/qianxiuqi/Desktop/TGML_Final/pyproject.toml:21)

### Full-run `report_contrasts.tex`

```tex
\begingroup\footnotesize\setlength{\tabcolsep}{2.5pt}%
\begin{tabular}{@{}llrrrrp{54pt}@{}}\toprule
Quantity & Definition & Estimate [95\% CI] ($^\circ$) & Fold range ($^\circ$) & $p$ raw & $p$ Holm & Reading \\
\midrule
GRAE $G_I$ (C1) & R2 $-$ sup. R2 & 0.5 [0.3, 0.6] & 0.2--0.9 & $<$0.001 & $<$0.001 & closed; C1 supported \\
GRAE $G_O$ & R1 $-$ R2 & 1.8 [1.3, 2.2] & 0.4--3.9 & -- & -- & closed \\
GRAE $G_M$ & R0 $-$ R1 & 6.4 [5.5, 7.4] & 3.4--10.3 & -- & -- & open, unstable \\
C2 & $G_O<5,\,G_M>5$ & -- & -- & 0.001 & 0.002 & supported; unstable \\
C3 & Sup. $-$ hybrid head, 12 & 5.9 [4.6, 7.4] & 5.0--6.2 & 0.108 & 0.108 & unresolved \\
C4 & $B_{\rm decoy}-B_{\rm scr}$, $\rho=1$ & 18.6 [16.9, 20.1] & 12.7--21.7 & $<$0.001 & $<$0.001 & supported \\
\midrule
AE $G_I$ & R2 $-$ sup. R2 & 2.1 [1.7, 2.6] & 1.0--2.6 & -- & -- & closed \\
AE $G_O$ & R1 $-$ R2 & 14.8 [13.4, 16.2] & 8.8--19.8 & -- & -- & open \\
AE $G_M$ & R0 $-$ R1 & 13.2 [11.9, 14.4] & 8.9--16.5 & -- & -- & open \\
\bottomrule
\end{tabular}\endgroup%
```

### Full-run `report_appendix_titration.tex`

```tex
\begingroup\footnotesize\setlength{\tabcolsep}{2.5pt}%
\begin{tabular}{@{}lrrp{92pt}p{92pt}@{}}\toprule
Added units & $\rho$ & $B$ [95\% CI] ($^\circ$) & GRAE fits following decoy (\%) & Hybrid fits following decoy (\%) \\
\midrule
Untuned (18) & 0.213 & 0.3 [0.1, 0.5] & 0.0 & 0.0 \\
Decoy ($k=16$) & 0.558 & 7.4 [6.2, 8.8] & 0.0 & 0.0 \\
Decoy ($k=24$) & 0.803 & 19.2 [17.9, 20.7] & 5.0 & 0.0 \\
Decoy ($k=31$) & 0.994 & 24.3 [22.8, 25.7] & 60.0 & 0.0 \\
Scrambled (31) & 1.001 & 5.7 [5.0, 6.4] & 0.0 & 0.0 \\
\bottomrule
\end{tabular}\endgroup%
```

- **Files changed by verification.** No content changes. Both builds regenerated all 16 snippets byte-for-byte. The custom `verifier` also compiled all 16 within the NeurIPS text width.
- **Commands.** `.venv/bin/python report/make_tables.py --run full` and `--run smoke` both exited 0. `.venv/bin/pytest -q tests/test_make_tables.py` passed all 23 table tests. The final `.venv/bin/python -m pytest -q` run passed all 199 tests with five warnings.
- **Open questions.** None for R1g.

VERDICT: pass-with-notes
_Full log: .agents/handoffs/logs/R1g-codex-review-20261207-040852.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24fc3-59dc-76a1-9f7c-057961ae330f_
