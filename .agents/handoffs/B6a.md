# B6a: experiments/h1_audit.py — Table 1 (audit, no network)

Effort: xhigh

## Goal
H1 replicates the exploratory audit under the frozen protocol: how much of
the ADn population's variance and topology is head direction. Produces
Table 1.

## Context
- Read first: `AGENTS.md`, `.agents/skills/tgml-methods/SKILL.md`,
  `docs/proposal.md` "H1 Audit" and "Data-level audit (H1)",
  `experiments/common.py` (B6), `tgml.audit`, `tgml.topology`,
  `tgml.decoders`, `tgml.stats` docstrings.
- Exploratory values to compare against (report a reversal as a
  discrepancy, do not tune toward them): supra-Poisson share 83%;
  sqrt-total share 66%; equal-weight R² 0.40 vs 0.45 surrogate; filtered
  loop ratio 2.58 vs null max 1.17; DREiMac rigid 41.9°, 72-bin lookup 12.9°;
  Bayesian decoder ≈ 9.6°.

- Decision (Claude, from the B4f2 verifier note): the pooled supra-Poisson
  share is defined only when its denominator Σ_u (Var_u − floor_u) is
  positive. Recompute and report that denominator next to the share; if it
  is ≤ 0 (in the full data or in a bootstrap resample), report the share as
  NaN with `denominator_nonpositive: true` and count such resamples; never
  report a share outside [−∞, 1] as if it were valid.

## Interfaces
- Consumes: `experiments.common` (B6), `tgml.*` (B1–B5).
- Produces: `results/<smoke|full>/h1_table1.{csv,tex,json}`; Table 1 rows per
  bin width (smoke: 0.2 s only) and per fold (smoke: fold 0):
  `supra_poisson_share` with a 20 s block-bootstrap 95% CI over test windows
  (resample blocks, recompute pooled FEV), `sqrt_total_share`,
  `equal_weight_r2` and the Poisson-surrogate value, `loop_ratio_filtered`
  and `loop_ratio_unfiltered` with the null maxima and p-values
  (= (1 + #null ≥ real)/(1 + n_shuffles)), `winding_number` of the DREiMac
  coordinate, rigid and monotone error of the DREiMac coordinate (fit the
  readouts with the coordinate as a 2-D code (cos, sin) on training windows,
  score on test windows of the filtered cloud), Bayesian decoder error on
  the fold's test block. Bin widths other than 0.2 s re-window the session
  with `load_session(bin_s=...)`.

## Scope
- May change: experiments/h1_audit.py
- Must not change: everything else.

## Done when
- [ ] `.venv/bin/python experiments/h1_audit.py --smoke` exits 0 in under 5 minutes and writes `results/smoke/h1_table1.csv`, `.tex`, `.json`.
- [ ] The JSON records wall time per step, n_shuffles, n_landmarks, seeds.
- [ ] Final message: the smoke Table 1 values next to the exploratory values above (smoke settings are tiny, so differences are expected; flag any that differ by more than a factor of 2).

## Result (filled in by the receiver)

## Result — codex (implement), 2026-12-06 23:22, exit 0

B6a passed independent verification. `.venv/bin/python experiments/h1_audit.py --smoke` exited 0 in **10.39 seconds** and wrote Table 1 in all three formats. The filtered loop ratio was the only estimate more than twice its exploratory reference.

| Table 1 measure | Smoke, fold 0 at 200 ms | Exploratory |
|---|---:|---:|
| Supra-Poisson variance share | 79.4% (95% CI 74.4–83.1%) | 83% |
| Square-root-count variance share | 63.7% | 66% |
| Equal-weight R², observed / Poisson surrogate | 0.346 / 0.433 | 0.40 / 0.45 |
| Filtered loop ratio / null maximum | **5.26** / 1.21 | **2.58** / 1.17 |
| Unfiltered loop ratio / null maximum | 1.44 / 1.18 | 1.005 / — |
| DREiMac winding number | +1 | +1 |
| DREiMac rigid error | 63.2° | 41.9° |
| DREiMac calibrated error | 25.5° (monotone) | 12.9° (72-bin lookup) |
| Bayesian decoder error | 10.8° | ≈9.6° |

The filtered loop ratio was **2.04×** its exploratory value. Both loop-ratio tests gave *p* = 1/11, the smallest attainable value with 10 shuffles. The independently recomputed supra-Poisson denominator was **174.123**. All 200 bootstrap draws had positive denominators and valid shares.

DREiMac used the transductive wake cloud. Its readouts used 720 covered training windows and scored 1,510 covered test windows. The Bayesian decoder used 720 natural training windows and scored all 1,840 test windows.

**Files changed.** Added [h1_audit.py](/Users/qianxiuqi/Desktop/TGML_Final/experiments/h1_audit.py) and generated [CSV](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h1_table1.csv), [LaTeX](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h1_table1.tex), and [JSON](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h1_table1.json). Changes are uncommitted.

**Additional checks.** `.venv/bin/pytest tests/test_topology.py tests/test_stats.py tests/test_readouts.py -q` passed 74 tests. Seven temporary audit tests passed, including exact zero-denominator handling. An isolated smoke run also produced rows at 400 ms and 1 s.

**Open questions.** None.
_Full log: .agents/handoffs/logs/B6a-codex-implement-20261206-231833.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24eb9-8f50-7402-86b4-ea2e97b1c86a_

## Result — codex (review), 2026-12-06 23:25, exit 0

B6a met all three smoke-run acceptance checks. Two issues block Table 1 from the report.

1. **High — the topology null shifts across tracking gaps.** The script rolls each unit’s counts after 618 missing bins have been removed. In the first shuffle, one unit’s fixed row offset corresponds to 79 different elapsed-time lags. I repeated the null on the complete 9,794-bin wake grid. The filtered null maximum changed from **1.210 to 1.546**, and the unfiltered maximum changed from **1.180 to 1.154**. Both smoke p-values remained 1/11. Apply each unit’s circular shift on the complete grid, then select the original 9,176 tracking-valid windows. [h1_audit.py:111](/Users/qianxiuqi/Desktop/TGML_Final/experiments/h1_audit.py:111) · [topology.py:130](/Users/qianxiuqi/Desktop/TGML_Final/src/tgml/topology.py:130)
2. **High — Table 1 understates the variance shares by a factor of 100.** The report caption specifies percent, while the LaTeX table prints `0.794` for **79.4%**. Multiply the two variance shares and the supra-Poisson confidence limits by 100 in the LaTeX export, and label those rows `%`. [h1_audit.py:247](/Users/qianxiuqi/Desktop/TGML_Final/experiments/h1_audit.py:247) · [main.tex:65](/Users/qianxiuqi/Desktop/TGML_Final/report/main.tex:65)
3. **Reporting — the primary estimate loses its seed spread.** The JSON saves the pooled supra-Poisson share but omits the individual seed estimates. Independently refitting the four registered seeds gave **78.34%–79.38%** on fold 0. Save each seed’s share alongside its other scores so the report can give the specified spread. [h1_audit.py:199](/Users/qianxiuqi/Desktop/TGML_Final/experiments/h1_audit.py:199) · [proposal.md:192](/Users/qianxiuqi/Desktop/TGML_Final/docs/proposal.md:192)
4. **Reporting — the decoder rows use different samples.** Both DREiMac readouts use the same 720 training and 1,510 test windows. The Bayesian decoder uses 720 training and 1,840 test windows, with only 80 training IDs shared across methods. Label the two populations in the LaTeX table so readers can identify the paired rigid–monotone comparison. [h1_audit.py:173](/Users/qianxiuqi/Desktop/TGML_Final/experiments/h1_audit.py:173) · [h1_audit.py:192](/Users/qianxiuqi/Desktop/TGML_Final/experiments/h1_audit.py:192)

| Table 1 measure | Smoke, fold 0 at 200 ms | Exploratory |
|---|---:|---:|
| Supra-Poisson share | 79.4% (95% CI 74.4–83.1%) | 83% |
| Square-root-count share | 63.7% | 66% |
| Equal-weight R², observed / surrogate | 0.346 / 0.433 | 0.40 / 0.45 |
| Filtered loop ratio / reported null maximum | **5.258** / 1.210 | **2.58** / 1.17 |
| Unfiltered loop ratio / reported null maximum | 1.439 / 1.180 | 1.005 / — |
| DREiMac winding number | +1 | +1 |
| DREiMac rigid error | 63.22° | 41.9° |
| DREiMac calibrated error | 25.45° (monotone) | 12.9° (72-bin lookup) |
| Bayesian decoder error | 10.83° | ≈9.6° |

Only the observed filtered loop ratio crossed the factor-of-two threshold (**2.04×**).

**Commands and files.** `.venv/bin/python experiments/h1_audit.py --smoke` exited 0 in **10.74 s** here and **10.84 s** in the custom verifier’s run. Both produced byte-identical CSV and LaTeX tables. The JSON recorded 12 timed stages, 10 shuffles, 300 landmarks, 200 bootstrap draws and seed 4840. Independent resampling of the actual 20-second blocks reproduced the denominator **174.123**, the share and both confidence limits. All 200 draws were valid. The topology, statistics and readout test suites passed **74 tests**. Verification regenerated only the three smoke outputs. [CSV](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h1_table1.csv) · [LaTeX](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h1_table1.tex) · [JSON](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h1_table1.json)

**Open question.** Which follow-up brief owns the tuning-curve circular coordinate and residual analyses specified for the wider H1 study? [proposal.md:124](/Users/qianxiuqi/Desktop/TGML_Final/docs/proposal.md:124) · [proposal.md:128](/Users/qianxiuqi/Desktop/TGML_Final/docs/proposal.md:128)

VERDICT: fail
_Full log: .agents/handoffs/logs/B6a-codex-review-20261206-232248.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24ebd-7243-7d73-9a20-8a672e0b1571_

_Auto-escalation: verifier returned VERDICT: fail (applied by Claude; verify ran before the escalation script); Effort raised from high to xhigh for the next attempt._

## Claude troubleshooting, round 1, 2026-12-06 23:35

Verifier findings accepted; decisions and fixes are in `.agents/handoffs/B6af.md`. A second round on this task runs the troubleshooter on Fable 5.2 at effort max.
