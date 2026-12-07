# B5f: Fix exact-margin ties and NaN endpoints in the statistics layer

Effort: high

## Goal
A difference that equals the 5° margin (up to floating-point roundoff), or
an interval with a missing endpoint, must never produce a "closed" or
"open" decision.

## Context
- Read first: `.agents/handoffs/B5.md` (brief, implementer result, the
  verifier's two findings), `src/tgml/stats.py`, `tests/test_stats.py`.
- Decisions (Claude):
  1. One module constant `_TIE_TOL = 1e-9` (degrees). In both bootstrap
     functions, tail probabilities are inclusive with tolerance:
     `p_above_margin = mean(boot <= margin + _TIE_TOL)`,
     `p_below_margin = mean(boot >= margin - _TIE_TOL)`.
  2. `classify_gap(lo, hi, margin)`: "unresolved" if either endpoint is NaN;
     "closed" if `hi < margin - _TIE_TOL`; "open" if `lo > margin + _TIE_TOL`;
     otherwise "unresolved".
  3. `decision_row` inherits this through `classify_gap`.

## Interfaces
- No signature changes.

## Scope
- May change: src/tgml/stats.py, tests/test_stats.py
- Must not change: everything else.

## Done when
- [ ] Regression tests: the verifier's five-identical-blocks case (every resample = 5° up to roundoff) → both tail probabilities 1 and `classify_gap` "unresolved", in both bootstrap functions; `classify_gap(nan, 4)` and `classify_gap(6, nan)` → "unresolved".
- [ ] `.venv/bin/pytest tests/test_stats.py -q` → all pass.

## Result (filled in by the receiver)

## Result — codex (implement), 2026-12-06 23:03, exit 0

B5f is implemented in [stats.py](/Users/qianxiuqi/Desktop/TGML_Final/src/tgml/stats.py) and [test_stats.py](/Users/qianxiuqi/Desktop/TGML_Final/tests/test_stats.py). Both bootstrap functions now count differences within `1e-9°` of the margin in both tails. The five-identical-block regression returns both tail probabilities as `1` and classifies the gap as `unresolved`. Either NaN endpoint also yields `unresolved`, including through `decision_row`.

- `.venv/bin/pytest tests/test_stats.py -q` — 7 new regression cases failed before the fix. All 28 tests passed afterward.
- `.venv/bin/pytest -q` — 83 passed, with one joblib warning about CPU core detection.

No open questions. Changes are uncommitted and ready for independent verification.
_Full log: .agents/handoffs/logs/B5f-codex-implement-20261206-230249.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24eab-2833-7d83-ba79-496db2042db1_

## Result — codex (review), 2026-12-06 23:04, exit 0

No findings. The independent `verifier` and my rerun both confirmed that B5f meets its acceptance criteria.

- `.venv/bin/pytest tests/test_stats.py -q` — **28 passed** in 0.11 s.
- An independent `.venv/bin/python` check reproduced the original failure case. The five identical blocks give exactly 5° by rational arithmetic. Across 10,000 resamples per bootstrap function, both CI endpoints rounded to `5.000000000000001°`, both tail probabilities were `1`, and the gap was `unresolved`.
- Either NaN endpoint produced `unresolved` in all three `decision_row` positions. Both tolerance boundaries and the adjacent values just outside them behaved as specified.

The applicable methods checks passed, including sector weighting, seeded reproducibility, paired 20 s block resampling, and public interfaces. No files changed during verification. No open questions.

VERDICT: pass
_Full log: .agents/handoffs/logs/B5f-codex-review-20261206-230340.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24eab-f185-7a21-909e-485a309ccec8_
