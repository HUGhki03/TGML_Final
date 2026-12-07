# B2f: Fix angle_head range edge case found by the B2 verifier

Effort: medium

## Goal
`angle_head` must return angles in [0, 2π) for every input, so sector
binning never yields sector 12.

## Context
- Read first: `.agents/handoffs/B2.md` (brief, implementer result, and the
  verifier's finding 1), `src/tgml/models.py`, `tests/test_models.py`.
- Finding: for s = 1, φ = 0, z = [[1.0, -1e-16]], `angle_head` returns
  exactly 2π (floating-point `% (2π)` of a tiny negative number).
- Decision (Claude): fix with a shared helper `tgml.models.wrap_2pi(a) ->
  np.ndarray` that maps to [0, 2π) and sends values ≥ 2π (after the modulo)
  to 0.0; use it in `angle_head` and anywhere else in models.py that wraps.

## Interfaces
- Produces: `tgml.models.wrap_2pi(a: np.ndarray) -> np.ndarray`; `angle_head`
  unchanged otherwise.

## Scope
- May change: src/tgml/models.py, tests/test_models.py
- Must not change: everything else.

## Done when
- [ ] New test `test_angle_head_range_edge`: the verifier's input gives a value in [0, 2π) and `wrap_2pi(np.array([-1e-16, 2*np.pi, 0.0]))` is all in [0, 2π).
- [ ] `.venv/bin/pytest tests/test_models.py -q` → all pass.

## Result (filled in by the receiver)

## Result — codex (implement), 2026-12-06 23:03, exit 0

B2f is ready for independent verification. In [models.py](/Users/qianxiuqi/Desktop/TGML_Final/src/tgml/models.py), `angle_head` now uses `wrap_2pi` to map a remainder rounded to `2π` back to `0.0`. The regression test in [test_models.py](/Users/qianxiuqi/Desktop/TGML_Final/tests/test_models.py) also checks that the representable angle immediately below `2π` is preserved.

- `.venv/bin/pytest tests/test_models.py::test_angle_head_range_edge -q` reproduced the bug before the fix, returning `6.283185307179586`.
- `.venv/bin/pytest tests/test_models.py -q` passed all 12 tests after the fix. Joblib emitted one CPU-count warning.
- `.venv/bin/pytest -q` reported 76 passed and 7 failed. All failures were in `tests/test_stats.py`, under the separate B5f brief, covering bootstrap margin ties and gap classification.

Only the two authorized files were edited. No commit was made. No open questions.
_Full log: .agents/handoffs/logs/B2f-codex-implement-20261206-230249.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24eab-282c-7642-a41c-ff71894aef69_

## Result — codex (review), 2026-12-06 23:04, exit 0

`angle_head` returned `0.0` radians, sector 0, for the reported input `[[1.0, -1e-16]]`. `wrap_2pi` mapped `[-1e-16, 2π, 0.0]` to three zeros and preserved the representable angle immediately below `2π`.

**Finding.** [tests/test_models.py:146](/Users/qianxiuqi/Desktop/TGML_Final/tests/test_models.py:146) assigns sectors using `floor(held_theta / (π/6))`. For the angle immediately below `2π`, that division rounds to `12.0`, so the test’s MAE calculation would omit the row. Replace that expression with `sector_of(held_theta)`, which assigns sector 11. Both methods agreed on all 720 held-out angles in the current test.

The independent `verifier` and I each ran `.venv/bin/pytest tests/test_models.py -q`. Both runs reported **12 passed**, with one joblib CPU-count warning. Independent `.venv/bin/python` boundary checks confirmed the results above.

**Files changed by verification:** none. SHA-256 fingerprints matched for both reviewed files. **Open questions:** none.

VERDICT: pass-with-notes
_Full log: .agents/handoffs/logs/B2f-codex-review-20261206-230335.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24eab-dc46-70a0-aedd-41a2c0608466_
