# B6ef: fix H1 residuals — 720 training windows per fit; time drift measured in-sample

Effort: max

## Goal
Fix the B6e verifier finding (see `B6e.md`, "Result — codex (review)") and a design flaw Claude found in the same numbers.

## Context
- Read first: `AGENTS.md` (section 5, rule 3), `.agents/handoffs/B6e.md` (brief and results), `experiments/h1_residuals.py`, `experiments/h1_audit.py` (how it draws its 720 windows), `experiments/common.py` (`prepare`, `seed_for`).
- Decisions already made (Claude):
  1. **720 windows per fit.** The B6e brief was wrong to use all of the fold's training windows. Per fold and seed index s, draw the 720 training windows exactly as the other experiments do (`common.prepare(ctx, ctx.folds[k], "natural", common.seed_for(ctx, k, s))`), and reuse that one draw for the tuning fit (`hd_variance_share` orders on those rows), the Poisson surrogate, the residual regression and the ring calibration. Score on the fold's full test block. Report each seed and the mean with min–max.
  2. **Session time cannot be validated across blocks.** With blocked cross-validation the test block is a contiguous stretch of time; a spline in session time has no training data there, so its held-out ΔR² measures extrapolation, not drift (smoke: −0.072). Therefore:
     - primary: in-sample unique ΔR² on the 720 training windows for each group (AHV, session time, other units), pooled over the 31 units and adjusted for the number of predictors, R²_adj = 1 − (1 − R²)(n − 1)/(n − p − 1);
     - secondary: held-out ΔR² on the test block for AHV and other units only, from a model without the time term.
     Do both for the recorded data and for the Poisson surrogate. Say in the table which rows are in-sample and which held-out.
  3. The ring-versus-DREiMac rows are descriptive (different calibration and test windows); the LaTeX caption says so.

## Interfaces
- Consumes: as B6e.
- Produces: `results/<smoke|full>/h1_residuals.{csv,tex,json}` with the per-seed values and the two ΔR² blocks.

## Scope
- May change: experiments/h1_residuals.py
- Must not change: everything else.

## Done when
- [ ] `.venv/bin/python experiments/h1_residuals.py --smoke` exits 0 in under 5 minutes.
- [ ] The JSON shows 720 training windows for every fit, the in-sample adjusted ΔR² per group, the held-out ΔR² for AHV and other units, real and surrogate.
- [ ] The surrogate's unique ΔR² for other units is near 0 in both blocks; report it.
- [ ] Final message: the new Table 1b next to the B6e version.

## Result (filled in by the receiver)

## Result — codex (implement), 2026-12-07 00:18, exit 0

B6ef passed independent verification. Tuning, Poisson surrogate generation, residual regression, and ring calibration all used the same **720 training windows**. The surrogate’s unique other-unit ΔR² was **−0.00082 in-sample** and **−0.02407 held out**. Adding the 18 other units lowered held-out R² by 2.41 percentage points on this seed.

### Table 1b · Smoke fold 0, 200 ms

Each cell gives **recorded ADn / Poisson surrogate**. B6e used 5,501 training windows for tuning and regression. Both versions scored all 1,840 test windows, with zero missing angular velocities. Smoke used one seed, 4840, so each B6ef estimate also equals its seed mean, minimum, and maximum. [B6e results](/Users/qianxiuqi/Desktop/TGML_Final/.agents/handoffs/B6e.md)

| Measure | B6e held out, including time | B6ef in-sample, adjusted | B6ef held out, AHV + other units |
|---|---:|---:|---:|
| All predictors, pooled R² | −0.07860 / −0.01099 | +0.01430 / −0.00499 | −0.02919 / −0.02783 |
| Angular head velocity, unique ΔR² | +0.01613 / −0.00006 | +0.00792 / −0.00055 | +0.00824 / −0.00198 |
| Session time, unique ΔR² | −0.07198 / −0.00592 | **+0.00497 / −0.00349** | — |
| Other units, unique ΔR² | −0.00288 / −0.00306 | −0.00046 / −0.00082 | −0.02581 / −0.02407 |
| Tangent residual energy | 27.39% / 6.73% | — | 26.19% / 6.60% |
| Gain residual energy | 14.47% / 6.44% | — | 14.32% / 6.37% |
| Isotropic reference | 3.23% / 3.23% | — | 3.23% / 3.23% |

The adjustment counted independent predictors beyond the intercept. The full smoke model had 27, and each reduced model used its own count.

| Coordinate | Calibration / test windows | Winding, both versions | B6e rigid / monotone MAE | B6ef rigid / monotone MAE |
|---|---:|---:|---:|---:|
| Label-informed tuning-curve ring | 720 / 1,840 | +1 | 14.04° / 11.15° | **13.68° / 10.88°** |
| DREiMac | 720 / 1,510 | +1 | 63.22° / 25.45° | 63.22° / 25.45° |

The coordinate comparison is descriptive because the calibration and test windows differ. Both errors are sector-balanced circular MAE. [DREiMac Table 1](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h1_table1.json)

- **Files changed.** Updated [h1_residuals.py](/Users/qianxiuqi/Desktop/TGML_Final/experiments/h1_residuals.py) and regenerated the smoke [CSV](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h1_residuals.csv), [LaTeX](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h1_residuals.tex), and [JSON](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h1_residuals.json). Changes are uncommitted.
- **Commands run.** `.venv/bin/python experiments/h1_residuals.py --smoke` exited 0 in **8.88 s**. Pytest passed **128 repository tests** and **7 temporary regression tests**. An independent rerun matched all three artifacts byte for byte. `pdflatex` produced a one-page table both directly and inside the report wrapper.
- **Open questions.** None.
_Full log: .agents/handoffs/logs/B6ef-codex-implement-20261207-000642.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24ee5-a472-7cc3-ab5b-39e563abca13_

## Result — codex (review), 2026-12-07 00:20, exit 0

B6ef resolves the training-window and time-drift findings. Tuning, surrogate rate estimation, residual regression, and ring calibration used the same **720 distinct training windows**. All **1,840 test windows** were scored. An independent Fourier and ridge calculation reproduced all 14 regression scores within \(2\times10^{-11}\).

**One report-layout finding.** When the report wrapper includes multiple Table 1b panels, it places them side by side and scales them together. Compiling fold 0 at all three registered bin widths reduced the table text to **2.65 pt**. The smallest fix is to typeset each fold and bin-width panel separately. This affects the PDF presentation only. [experiments/h1_residuals.py:295](/Users/qianxiuqi/Desktop/TGML_Final/experiments/h1_residuals.py:295) · [report/main.tex:17](/Users/qianxiuqi/Desktop/TGML_Final/report/main.tex:17)

### Table 1b · Smoke fold 0, 200 ms, seed 4840

Each cell gives **recorded ADn / Poisson surrogate**. B6e used 5,501 training windows for tuning and regression. B6ef used 720. With one smoke seed, each B6ef value also equals its mean, minimum, and maximum. [B6e results](/Users/qianxiuqi/Desktop/TGML_Final/.agents/handoffs/B6e.md) · [B6ef results](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h1_residuals.json)

| Measure | B6e held out, including time | B6ef in-sample, adjusted | B6ef held out, excluding time |
|---|---:|---:|---:|
| All predictors, pooled R² | −0.07860 / −0.01099 | +0.01430 / −0.00499 | −0.02919 / −0.02783 |
| Angular head velocity, unique ΔR² | +0.01613 / −0.00006 | +0.00792 / −0.00055 | +0.00824 / −0.00198 |
| Session time, unique ΔR² | −0.07198 / −0.00592 | +0.00497 / −0.00349 | — |
| Other units, unique ΔR² | −0.00288 / −0.00306 | −0.00046 / **−0.00082** | −0.02581 / **−0.02407** |
| Tangent residual energy | 27.39% / 6.73% | — | 26.19% / 6.60% |
| Gain residual energy | 14.47% / 6.44% | — | 14.32% / 6.37% |
| Isotropic reference | 3.23% / 3.23% | — | 3.23% / 3.23% |

| Coordinate | Calibration / test windows | Winding, both versions | B6e rigid / monotone MAE | B6ef rigid / monotone MAE |
|---|---:|---:|---:|---:|
| Label-informed tuning-curve ring | 720 / 1,840 | +1 | 14.04° / 11.15° | 13.68° / 10.88° |
| DREiMac | 720 / 1,510 | +1 | 63.22° / 25.45° | 63.22° / 25.45° |

Both readouts use sector-balanced circular MAE. The LaTeX caption correctly describes the coordinate comparison as descriptive because the calibration and test windows differ. [Table 1b LaTeX](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h1_residuals.tex:4)

- **Commands run.** `.venv/bin/python experiments/h1_residuals.py --smoke` exited 0 in 8.85 s. The custom verifier’s rerun exited 0 in 9.52 s. A separate `--folds 0` run verified the means and extrema across four seeds at all three bin widths. `.venv/bin/pytest -q -p no:cacheprovider` passed all 128 tests.
- **Files changed.** No repository file content changed. The regenerated smoke CSV, LaTeX, and JSON matched their original SHA-256 digests.
- **Open question.** The brief gives no numerical tolerance for “near zero.” The in-sample surrogate contribution was −0.00082. Adding the 18 other units lowered held-out surrogate R² by **2.41 percentage points** on the smoke seed.

VERDICT: pass-with-notes
_Full log: .agents/handoffs/logs/B6ef-codex-review-20261207-001800.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24eef-fc48-7b42-907f-434ea58d2ae9_
