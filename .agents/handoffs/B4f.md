# B4f: Fix the four defects the B4 verifier found (coverage, constant units, dtype, flat curves)

Effort: high

## Goal
Make `tgml.audit`, `tgml.topology.circular_coordinate` and
`tgml.surrogate.preferred_directions` give correct or explicitly-missing
values on every valid input, instead of silently misleading ones.

## Context
- Read first: `.agents/handoffs/B4.md` (brief, implementer result, the
  verifier's four findings with file:line), `src/tgml/audit.py`,
  `src/tgml/topology.py`, `src/tgml/surrogate.py`, `tests/test_topology.py`.
- Decisions (Claude):
  1. **Coverage (high).** A window outside every landmark ball has no
     circular coordinate. First choose DREiMac's cover parameter so that all
     retained windows are covered (e.g. a cover radius at or above the
     maximum distance from any retained window to its nearest landmark; read
     the installed dreimac 0.3.0 API to find the right argument). Windows
     that are still uncovered get NaN, never another landmark's angle.
     Add `tgml.topology.circular_coordinate_report(X, seed, cfg) -> dict`
     with keys `kept`, `coord` (NaN where uncovered), `n_uncovered`,
     `cover_radius`. Keep `circular_coordinate` returning `(kept, coord)`.
  2. **Constant units (high).** In `hd_variance_share`, decide constancy
     from the raw held-out counts (`np.ptp == 0`); such units have exactly
     zero variance, are excluded from `equal_weight_r2` (report
     `n_constant_units`), and contribute zero to pooled denominators.
  3. **dtype (medium).** Use `np.sqrt(counts, dtype=np.float64)`
     everywhere counts are square-rooted in these three modules.
  4. **Flat curves (low).** `preferred_directions` returns 0.0 for a unit
     whose binned tuning curve has zero peak-to-peak range (the documented
     convention).

## Interfaces
- Produces: `tgml.topology.circular_coordinate_report(X: np.ndarray, seed: int, cfg: dict) -> dict`;
  `hd_variance_share(...)` result gains key `n_constant_units`. All other
  B4 interfaces unchanged.

## Scope
- May change: src/tgml/audit.py, src/tgml/topology.py, src/tgml/surrogate.py, tests/test_topology.py
- Must not change: everything else.

## Done when
- [ ] Regression tests, one per finding: the verifier's synthetic ring (3,000 windows, 31 units) gives `n_uncovered == 0` or NaN exactly at the uncovered windows; a constant-count unit leaves `equal_weight_r2` finite and equal to the other units' mean; `uint8` counts give the same result as `int64`; a flat curve gives preferred direction 0.0.
- [ ] `.venv/bin/pytest tests/test_topology.py -q` → all pass.

## Result (filled in by the receiver)

## Result — codex (implement), 2026-12-06 23:05, exit 0

Fixed all four B4f defects. The coverage report marks uncovered windows as `NaN` and preserves the existing `circular_coordinate` interface. The audit counts constant held-out units, excludes them from equal-weight R², and gives them zero weight in pooled denominators. Count square roots use float64, and flat tuning curves return exactly `0.0` radians.

**Files changed** — [audit.py](/Users/qianxiuqi/Desktop/TGML_Final/src/tgml/audit.py), [topology.py](/Users/qianxiuqi/Desktop/TGML_Final/src/tgml/topology.py), [surrogate.py](/Users/qianxiuqi/Desktop/TGML_Final/src/tgml/surrogate.py), and [test_topology.py](/Users/qianxiuqi/Desktop/TGML_Final/tests/test_topology.py). Changes are uncommitted.

**Verification**

- All five new regression cases failed before implementation.
- `.venv/bin/pytest tests/test_topology.py -q` — **17 passed**. On the verifier’s ring, exactly 861 of 2,400 retained windows were outside the landmark balls, and exactly those 861 received `NaN`. A second ring achieved full coverage.
- `.venv/bin/pytest -q --continue-on-collection-errors` — **88 passed**, with the expected DREiMac coverage warning and a joblib CPU-count warning.

No open questions.
_Full log: .agents/handoffs/logs/B4f-codex-implement-20261206-230249.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24eab-282c-7b32-ba68-99fa2422b5b4_

## Result — codex (review), 2026-12-06 23:06, exit 0

All 17 tests passed, including the four requested regressions. **B4f fails verification** because perfectly predicted constant units can inflate H1’s primary variance estimate.

1. **High — Constant units inflate the pooled supra-Poisson score.** A model that predicted two spikes in every window scored **0%, 100%, and 200%** explained variance after appending zero, one, and two perfectly predicted constant units. The numerator subtracts each constant unit’s Poisson floor, while the denominator excludes it. Use an effective floor of zero for constant units in both sums, retain their prediction errors, and add this mean-only regression. The existing test expects the inconsistent calculation. [audit.py:117](/Users/qianxiuqi/Desktop/TGML_Final/src/tgml/audit.py:117) · [test_topology.py:237](/Users/qianxiuqi/Desktop/TGML_Final/tests/test_topology.py:237)
2. **Medium — A non-flat curve can have an undefined preferred direction.** Two equal peaks in opposite bins have zero first circular moment. The same unit received a direction of **1.658 radians** alone and **0.004 radians** when repeated across 31 columns. That arbitrary angle controls its rotation in the surrogate. Detect a vanishing first moment with a scale-aware tolerance and handle the undefined direction explicitly before alignment. Preserve the documented zero convention for flat curves. [surrogate.py:29](/Users/qianxiuqi/Desktop/TGML_Final/src/tgml/surrogate.py:29)
3. **Low — A preferred direction can equal `2π`.** Equal peaks in the first and last of 72 bins returned exactly `2π`. A caller using the documented `[0, 2π)` range can then compute bin index 72. Map an exact wrapped endpoint of `2π` to zero. [surrogate.py:29](/Users/qianxiuqi/Desktop/TGML_Final/src/tgml/surrogate.py:29)

**Verification.** `.venv/bin/pytest tests/test_topology.py -q` passed all 17 tests. The custom `verifier` independently recomputed landmark distances with `.venv/bin/python`. On the first ring, exactly 861 of 2,400 retained windows were uncovered, and their positions matched the `NaN` mask exactly. The second ring had full coverage. The constant-unit equal-weight R², `uint8`/`int64` equivalence, and flat-curve checks also passed.

Verification changed no files. SHA-256 fingerprints matched for all four reviewed files. No open questions.

VERDICT: fail
_Full log: .agents/handoffs/logs/B4f-codex-review-20261206-230505.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24ead-3a21-7a73-b2e0-e04c39134e06_
