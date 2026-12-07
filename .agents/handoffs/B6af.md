# B6af: fix H1 audit — topology null on the complete grid, percent units, seed spread, sample labels

Effort: xhigh

## Goal
Fix the four findings of the B6a verifier (see `B6a.md`, "Result — codex (review)") so Table 1 can enter the report.

## Context
- Read first: `AGENTS.md`, `.agents/skills/tgml-methods/SKILL.md`, `.agents/handoffs/B6a.md` (brief and both results), `docs/proposal.md` "Diagnostics of the codes" (persistent homology null) and "H1 Audit".
- Decisions already made (Claude):
  1. **Unit-shift null on the complete wake grid.** A circular lag is a shift in time, so it must be applied on the complete 0.2 s wake grid (9,794 bins), not on the 9,176 tracking-valid rows. Add `tgml.data.load_wake_grid(nwb_path, bin_s) -> tuple[np.ndarray, np.ndarray]` returning `(counts, starts)`: integer counts `(n_grid, n_units)` on the same edges `load_session` uses, and window starts `(n_grid,)` seconds. Add an optional argument `valid: np.ndarray | None = None` to `tgml.topology.unit_shift_null`: when given, `counts` is the complete grid, each unit is rolled on the grid (lag bounds from the grid length), and only rows where `valid` is True enter the pipeline. `None` keeps today's behavior exactly. In `h1_audit.py`, build `valid` by matching `session.t` to grid starts (exact index via `np.rint((t - wake_start)/bin_s)`), assert it selects exactly the session windows, and pass the ADn columns of the grid.
  2. **Percent.** In the LaTeX export, the supra-Poisson share, its CI limits and the square-root-count share are ×100 with `%` in the row label. CSV and JSON keep fractions but name the unit in the column/key (`*_frac`).
  3. **Seed spread.** Save each registered seed's supra-Poisson share (and every other seed-dependent score) in the JSON, and report min–max across seeds beside the pooled estimate in Table 1.
  4. **Sample labels.** Table 1 states the windows behind each row: DREiMac rows use the density-filtered cloud (give n train / n test); the Bayesian decoder uses the fold's full test block.
- The verifier's open question (tuning-curve circular coordinate and residual analyses) is owned by the new brief B6e, not here.

## Interfaces
- Consumes: `tgml.data.load_session`, `tgml.topology.loop_stats`, `experiments.common`.
- Produces: `tgml.data.load_wake_grid(nwb_path: str, bin_s: float = 0.2) -> tuple[np.ndarray, np.ndarray]`; `tgml.topology.unit_shift_null(counts, seed, n_shuffles, cfg, density_filter, transform=np.sqrt, valid=None) -> dict` (same return keys); `results/<smoke|full>/h1_table1.{csv,tex,json}` as before plus per-seed values.

## Scope
- May change: experiments/h1_audit.py, src/tgml/data.py, tests/test_data.py, src/tgml/topology.py, tests/test_topology.py
- Must not change: everything else.

## Done when
- [ ] New tests pass: `test_load_wake_grid_matches_session_windows` (grid rows selected by `valid` equal `session.counts` exactly; grid length 9,794 at 0.2 s) and `test_unit_shift_null_rolls_on_complete_grid` (toy grid with a gap: the valid rows after one shuffle equal the full-grid roll restricted to valid rows, not a roll of the filtered rows; `valid=None` reproduces the old output bit for bit).
- [ ] `.venv/bin/pytest tests/test_data.py tests/test_topology.py -q` passes.
- [ ] `.venv/bin/python experiments/h1_audit.py --smoke` exits 0 in under 5 minutes; `h1_table1.tex` shows shares in percent with `%`; JSON holds per-seed values and the windows per row.
- [ ] Final message: the new smoke Table 1 next to the old one (null maxima before/after the grid fix).

## Result (filled in by the receiver)

## Result — codex (implement), 2026-12-06 23:40, exit 0

B6af passed independent verification. Shifting each unit on the complete 9,794-bin wake grid changed the filtered null maximum from **1.210 to 1.546** and the unfiltered maximum from **1.180 to 1.154**. Both p-values remained **1/11**.

| Smoke Table 1 · fold 0, 200 ms | Previous LaTeX | Corrected LaTeX |
|---|---:|---:|
| Filtered loop ratio / null maximum | 5.258 / 1.210 | 5.258 / **1.546** |
| Unfiltered loop ratio / null maximum | 1.439 / 1.180 | 1.439 / **1.154** |
| Supra-Poisson share (95% CI) | 0.794 (0.744–0.831) | **79.4% (74.4–83.1%)** |
| Square-root-count share | 0.637 | **63.7%** |
| Pooled variance above floor | 174.123 | 174.123 |
| Equal-weight R², observed / surrogate | 0.346 / 0.433 | 0.346 / 0.433 |
| DREiMac winding number | +1 | +1 |
| DREiMac rigid / monotone MAE | 63.224° / 25.452° | 63.224° / 25.452° |
| Bayesian MAE | 10.828° | 10.828° |

Table 1 now labels the DREiMac readouts’ **720 training / 1,510 density-filtered test windows** and the Bayesian decoder’s **720 training / 1,840 full-block test windows**. CSV and JSON retain fractions in `*_frac` fields. JSON records all eight seed-dependent scores for each seed.

The standard smoke run uses one seed. A separate fold-0 check with all four registered seeds reproduced a pooled supra-Poisson share of **78.8%**, with a **78.3–79.4%** seed range.

**Files changed.** [H1 audit](/Users/qianxiuqi/Desktop/TGML_Final/experiments/h1_audit.py), [data loader](/Users/qianxiuqi/Desktop/TGML_Final/src/tgml/data.py), [topology](/Users/qianxiuqi/Desktop/TGML_Final/src/tgml/topology.py), [data tests](/Users/qianxiuqi/Desktop/TGML_Final/tests/test_data.py), and [topology tests](/Users/qianxiuqi/Desktop/TGML_Final/tests/test_topology.py). Regenerated the smoke [LaTeX table](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h1_table1.tex), [CSV](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h1_table1.csv), and [JSON](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h1_table1.json). Changes are uncommitted.

**Commands run.** `.venv/bin/pytest tests/test_data.py tests/test_topology.py -q` passed **31 tests**. `.venv/bin/python experiments/h1_audit.py --smoke` exited **0** in **14.70 seconds**.

**Open questions.** None.
_Full log: .agents/handoffs/logs/B6af-codex-implement-20261206-233549.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24ec9-5dfe-76c2-8ee7-c1ef59e4c922_

## Result — codex (review), 2026-12-06 23:43, exit 0

All four B6af fixes passed independent verification. Rebuilding the null directly from NWB timestamps reproduced the corrected maxima of **1.546 filtered** and **1.154 unfiltered**. Both smoke p-values were **1/11**.

**One report-layout finding.** The exporter writes one panel per bin width, and the report scales all three panels together. A LaTeX check using smoke values repeated across the registered three widths and five folds measured about 2,600 pt of content in a 397 pt column. That reduces 10 pt text to roughly 1.5 pt. Before including the full table, stack the width panels, size each separately, and wrap the seed ranges below the estimates. The single-panel smoke table fits. [h1_audit.py:293](/Users/qianxiuqi/Desktop/TGML_Final/experiments/h1_audit.py:293) · [main.tex:17](/Users/qianxiuqi/Desktop/TGML_Final/report/main.tex:17)

| Smoke Table 1, fold 0 at 200 ms | Previous | Verified |
|---|---:|---:|
| Filtered loop ratio / null maximum | 5.258 / 1.210 | 5.258 / **1.546** |
| Unfiltered loop ratio / null maximum | 1.439 / 1.180 | 1.439 / **1.154** |
| Supra-Poisson share (95% CI) | 0.794 (0.744–0.831) | **79.4% (74.4–83.1%)** |
| Square-root-count share | 0.637 | **63.7%** |
| Pooled variance above floor | 174.123 | 174.123 |
| Equal-weight R², observed / surrogate | 0.346 / 0.433 | 0.346 / 0.433 |
| DREiMac winding / radial CV | +1 / — | +1 / 1.21 × 10⁻¹⁶ |
| DREiMac rigid / monotone MAE | 63.224° / 25.452° | 63.224° / 25.452° |
| Bayesian MAE | 10.828° | 10.828° |

The table identifies **720 training / 1,510 density-filtered test windows** for DREiMac and **720 training / 1,840 full-block test windows** for Bayes. CSV and JSON store the shares as fractions in `*_frac` fields. JSON retains all eight seed-dependent scores. Direct resampling of the 20-second blocks reproduced both smoke confidence limits. A separate four-seed fold-0 check gave a pooled share of **78.8%**, with a **78.3–79.4%** seed range.

**Commands and files.** `.venv/bin/pytest tests/test_data.py tests/test_topology.py -q` passed all **31 tests**, including the complete-grid and legacy `valid=None` checks. `.venv/bin/python experiments/h1_audit.py --smoke` exited 0 in **10.15 s** here and **10.78 s** in the custom verifier’s run. Verification regenerated the three smoke outputs. CSV and LaTeX were byte-identical across runs. Fingerprints matched for all five reviewed files and the frozen configuration. [CSV](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h1_table1.csv) · [LaTeX](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h1_table1.tex) · [JSON](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h1_table1.json)

**Open questions.** None.

VERDICT: pass-with-notes
_Full log: .agents/handoffs/logs/B6af-codex-review-20261206-234038.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24ecd-c943-7610-a4a8-f07296f1b586_
