# R1f: fix the contrasts table — C3 in its registered direction; one stability flag per reading

Effort: high

## Goal
Fix two issues in `report/make_tables.py` found in the R1 review (see `R1.md`, "Result — codex (review)", finding 1) and by Claude.

## Context
- Read first: `.agents/handoffs/R1.md` (brief and both results), `report/make_tables.py` lines 180–270, `results/smoke/h3_budget.json` (`contrast_direction` = "sup(head) minus hybrid(head), degrees"), `results/smoke/h2_gaps.json` (`grae.G_I.unstable`, `C1.unstable`).
- Decisions already made (Claude):
  1. **C3 direction.** The R1 brief wrongly said "hybrid − supervised AE"; the registered contrast is supervised AE (head) − hybrid (head) at 12 labels, positive when the hybrid helps, supported when it exceeds +5° (proposal H3). Print C3 exactly as `h3_budget.json` stores it (no sign flip) with definition "Sup. $-$ hybrid head, 12", in both `report_contrasts.tex` and `report_appendix_budget.tex`; the support condition is diff > +margin with Holm p < 0.05. Remove `_hybrid_minus_sup` if nothing else needs it.
  2. **One flag per reading.** In the combined GRAE $G_I$ (C1) row, the gap reading ("closed/open/unresolved") gets "unstable" only from `grae.G_I.unstable` (margins ±5), and the C1 reading ("supported / not supported") only from `C1.unstable` (margin +5). Print e.g. "closed; C1 supported, unstable" so the reader sees which reading the flag belongs to. Apply the same rule wherever a row combines two readings.
  3. Add tests: the two-fold case from the review (fold estimates −6° and −2°: gap unstable, C1 stable → C1 not marked unstable); C3 printed with the JSON's sign.

## Interfaces
- Consumes / Produces: as R1.

## Scope
- May change: report/make_tables.py, tests/test_make_tables.py, results/smoke/report_*.tex
- Must not change: everything else.

## Done when
- [ ] `.venv/bin/python report/make_tables.py --run smoke` exits 0; smoke `report_contrasts.tex` shows C3 = 5.5 [1.6, 9.8].
- [ ] New tests pass with the full suite; every table still ≤ 397 pt wide.
- [ ] Final message: the new contrasts table as text.

## Result (filled in by the receiver)

## Result — codex (implement), 2026-12-07 03:03, exit 0

C3 now uses the registered direction in both smoke tables. At 12 labels, the supervised head’s error exceeded the hybrid head’s by **5.5° [1.6°, 9.8°]**. The estimate exceeds the +5° margin, but Holm p = 0.570, so C3 is **not supported**. In the two-fold regression case (−6°, −2°), only the gap is marked unstable.

### Smoke contrasts table

| Quantity | Definition | Estimate [95% CI] (°) | Fold range (°) | Raw p | Holm p | Reading |
|---|---|---:|---:|---:|---:|---|
| GRAE Gᵢ (C1) | R2 − supervised R2 | 0.6 [0.2, 0.8] | 0.6 | <0.001 | <0.001 | Closed; C1 supported |
| GRAE Gₒ | R1 − R2 | −0.3 [−0.7, 0.0] | −0.3 | <0.001 | — | Closed |
| GRAE Gₘ | R0 − R1 | 4.7 [2.8, 6.3] | 4.7 | 0.650 | — | Unresolved |
| C2 | Gₒ < 5° and Gₘ > 5° | — | — | 0.650 | 0.650 | Not supported |
| C3 | Sup. − hybrid head, 12 | 5.5 [1.6, 9.8] | 5.5 | 0.285 | 0.570 | Not supported |
| C4 | Decoy B − scrambled B at ρ = 1 | 31.7 [28.6, 34.9] | 31.7 | <0.001 | <0.001 | Supported |
| AE Gᵢ | R2 − supervised R2 | 1.9 [1.1, 2.4] | 1.9 | <0.001 | — | Closed |
| AE Gₒ | R1 − R2 | 10.0 [7.6, 12.5] | 10.0 | 1.000 | — | Open |
| AE Gₘ | R0 − R1 | 5.5 [3.8, 6.8] | 5.5 | 0.350 | — | Unresolved |

**Files changed.** [Table generator](/Users/qianxiuqi/Desktop/TGML_Final/report/make_tables.py), [regression tests](/Users/qianxiuqi/Desktop/TGML_Final/tests/test_make_tables.py), [smoke contrasts table](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/report_contrasts.tex), and [smoke budget appendix](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/report_appendix_budget.tex). Changes are uncommitted.

**Verification.** `.venv/bin/python report/make_tables.py --run smoke` exited 0. `.venv/bin/pytest -q` passed all 165 tests with three library warnings. `pdflatex` compiled all eight smoke tables without overfull boxes. The contrasts table measured 377.66 pt and the widest table measured 394.99 pt, within the 397 pt limit. An independent verifier reproduced C3 from held-out predictions and confirmed all four combinations of the two stability flags.

**Open questions.** None.
_Full log: .agents/handoffs/logs/R1f-codex-implement-20261207-030129.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24f85-a8ca-74f3-8127-c0b72fdba4bc_

## Result — codex (review), 2026-12-07 03:05, exit 0

Both R1f fixes pass verification. At 12 labels, the supervised head’s error exceeded the hybrid head’s by **5.5° [1.6°, 9.8°]**. An independent calculation from 1,840 held-out windows reproduced the estimate, interval, and Holm p = 0.570. C3 does not meet the registered support criterion. Both tables print the correct direction. [Contrasts table](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/report_contrasts.tex:9) · [Budget appendix](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/report_appendix_budget.tex:8)

All four combinations of the gap and C1 stability flags rendered correctly. With fold estimates of −6° and −2°, only the gap is marked unstable. [Table generator](/Users/qianxiuqi/Desktop/TGML_Final/report/make_tables.py:185) · [Regression test](/Users/qianxiuqi/Desktop/TGML_Final/tests/test_make_tables.py:114)

### Smoke contrasts table

The smoke run contains one fold, so each fold range has one value.

| Quantity | Definition | Estimate [95% CI] (°) | Fold range (°) | Raw p | Holm p | Reading |
|---|---|---:|---:|---:|---:|---|
| GRAE Gᵢ (C1) | R2 − supervised R2 | 0.6 [0.2, 0.8] | 0.6 | <0.001 | <0.001 | Closed; C1 supported |
| GRAE Gₒ | R1 − R2 | −0.3 [−0.7, 0.0] | −0.3 | <0.001 | — | Closed |
| GRAE Gₘ | R0 − R1 | 4.7 [2.8, 6.3] | 4.7 | 0.650 | — | Unresolved |
| C2 | Gₒ < 5° and Gₘ > 5° | — | — | 0.650 | 0.650 | Not supported |
| C3 | Sup. − hybrid head, 12 | 5.5 [1.6, 9.8] | 5.5 | 0.285 | 0.570 | Not supported |
| C4 | Decoy B − scrambled B at ρ = 1 | 31.7 [28.6, 34.9] | 31.7 | <0.001 | <0.001 | Supported |
| AE Gᵢ | R2 − supervised R2 | 1.9 [1.1, 2.4] | 1.9 | <0.001 | — | Closed |
| AE Gₒ | R1 − R2 | 10.0 [7.6, 12.5] | 10.0 | 1.000 | — | Open |
| AE Gₘ | R0 − R1 | 5.5 [3.8, 6.8] | 5.5 | 0.350 | — | Unresolved |

**Commands and results**

- `.venv/bin/python report/make_tables.py --run smoke` exited 0 and regenerated all eight tables byte-for-byte.
- `.venv/bin/pytest -q` passed all 165 tests with three library warnings.
- `pdflatex` compiled each smoke table without overfull boxes. The contrasts table measured 377.66 pt. The widest table, the sensitivity appendix, measured 394.99 pt against the 397 pt limit.

**Files changed by verification.** No source, config, test, brief, or result contents changed.  
**Open questions.** None for R1f.

VERDICT: pass
_Full log: .agents/handoffs/logs/R1f-codex-review-20261207-030349.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24f87-cc57-72e1-beb1-8f1cc72a38c4_
