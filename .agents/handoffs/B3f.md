# B3f: Make winding_number robust to centre crossings (figure-eight must give 0)

Effort: high

## Goal
`tgml.readouts.winding_number` must return 0 for a figure-eight code at any
sampling phase, and ±1 for a ring, because H1/H2 report the winding number
of every code as evidence of topology.

## Context
- Read first: `.agents/handoffs/B3.md` (brief, implementer result, the
  verifier's blocking finding 1 with its reproducer), `src/tgml/readouts.py`
  (around lines 260–290), `tests/test_readouts.py`.
- Reproducer from the verifier:
  `theta = np.sort(np.r_[0., (np.arange(719) + offset) * 2*np.pi/719])`,
  `z = np.c_[np.sin(theta), np.sin(2*theta)]` → −1 at offset 0.25, +1 at 0.75.
- Decision (Claude): compute the winding of the **conditional-mean curve**
  (per θ bin, the mean code vector, not the circular mean of angles), around
  the Taubin center, as the sum of wrapped angle increments between
  consecutive bin means divided by 2π, rounded. If any bin mean lies within
  `tol · RMS radius` of the center (`tol = 0.05`), or any increment is within
  `tol` radians of ±π, the winding is undefined there: return 0 and set a
  flag. Expose the flag through a new function
  `winding_report(z, theta, n_bins=36) -> dict` with keys `winding`,
  `ambiguous` (bool), `min_radius_ratio`, `max_abs_increment`;
  `winding_number` returns `winding_report(...)["winding"]`.

## Interfaces
- Produces: `tgml.readouts.winding_report(z: np.ndarray, theta: np.ndarray, n_bins: int = 36) -> dict`; `winding_number` keeps its signature.

## Scope
- May change: src/tgml/readouts.py, tests/test_readouts.py
- Must not change: everything else.

## Done when
- [ ] `test_winding_number` covers: ring → +1; reflected ring → −1; figure-eight at offsets 0, 0.25, 0.5, 0.75 → 0; a ring traversed twice (θ → 2θ) → ±2; a noisy ring (noise 0.1) → +1.
- [ ] `.venv/bin/pytest tests/test_readouts.py -q` → all pass.

## Result (filled in by the receiver)

## Result — codex (implement), 2026-12-06 23:05, exit 0

B3f passed independent verification. `winding_number` returned zero with `ambiguous=True` in `winding_report` for all 1,024 figure-eight sampling offsets checked. The ring returned +1, its reflection −1, the double ring +2, and the noisy ring +1.

Only [readouts.py](/Users/qianxiuqi/Desktop/TGML_Final/src/tgml/readouts.py) and [test_readouts.py](/Users/qianxiuqi/Desktop/TGML_Final/tests/test_readouts.py) changed. Changes are uncommitted.

- `.venv/bin/pytest tests/test_readouts.py -q -k winding --tb=short` reproduced the original −1 and +1 failures before the fix.
- `.venv/bin/pytest tests/test_readouts.py -q` passed all 18 tests with one joblib CPU-count warning.
- `.venv/bin/pytest -q` passed all 93 tests with the joblib warning and one landmark-coverage warning.

Open questions: none.
_Full log: .agents/handoffs/logs/B3f-codex-implement-20261206-230431.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24eac-b642-7942-9cbc-5be8a983a0fc_

## Result — codex (review), 2026-12-06 23:07, exit 0

**B3f fails the sampling-phase requirement.** All 18 readout tests pass, but a noiseless figure-eight can still report a full turn in either direction.

1. **A crossing between consecutive bin means can escape the ambiguity check.** In the reproducer below, changing only `phase` from `0` to `π/2` to `3π/2` gives windings **0, +1, −1**. Both nonzero results have `ambiguous=False`. Every bin contains 18–23 samples. At `π/2`, the closest bin mean is 0.183 RMS radii from the fitted centre, but the edge between adjacent means passes within **0.00631**. The implementation follows the brief’s vertex and angle checks. The smallest fix for this case is to extend the existing 0.05 RMS distance check to every edge, including the closing edge, and add the two failing phases as regressions. [readouts.py:283](/Users/qianxiuqi/Desktop/TGML_Final/src/tgml/readouts.py:283) · [test_readouts.py:138](/Users/qianxiuqi/Desktop/TGML_Final/tests/test_readouts.py:138)

   ```python
   a = (np.arange(719) + 0.25) * 2 * np.pi / 719
   theta = np.r_[0., (a + 0.1 * np.sin(a) + phase) % (2 * np.pi)]
   z = np.c_[np.sin(theta), np.sin(2 * theta)]
   ```

2. **An exactly collapsed code can be marked unambiguous.** For 720 identical rows `[0.1, 0.2]`, floating-point centring produces an RMS radius of `5.59e-16`. The report returns `min_radius_ratio ≈ 1` and `ambiguous=False` for a curve consisting of one point. The smallest fix is to detect identical rows before fitting the circle and return the documented zero-radius diagnostics. [readouts.py:269](/Users/qianxiuqi/Desktop/TGML_Final/src/tgml/readouts.py:269)

The custom `verifier` and I independently reproduced the phase failure. `.venv/bin/pytest tests/test_readouts.py -q` passed all 18 tests with one joblib CPU-count warning. An additional `.venv/bin/python` sweep confirmed `(0, True)` at all 1,024 offsets of the original reproducer. Independent signed ray-crossing counts confirmed +1, −1 and +2 for the ring controls. The requested interfaces, radian units, seeded noise and diagnostic use of labels passed review.

Files changed during verification: none. Open decision: whether to extend the ambiguity rule to polygon edges.

VERDICT: fail
_Full log: .agents/handoffs/logs/B3f-codex-review-20261206-230550.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24ead-e989-7a41-825f-2920d00974cd_
