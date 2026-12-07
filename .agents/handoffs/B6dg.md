# B6dg: H4 full-run feasibility — source bins on the complete grid; per-fold lag correlations

Effort: xhigh

## Goal
Make H4 runnable on all five folds and report the lag-correlation check where it matters (see `B6df.md`, "Result — codex (review)").

## Context
- Read first: `AGENTS.md`, `.agents/handoffs/B6df.md` (brief and results), `experiments/h4_titration.py`, `tgml.data.load_wake_grid` (added in B6af), `tgml.splits` (fold blocks and guards), `docs/proposal.md` "Nuisance operations (H4)".
- Decisions already made (Claude). The B6df rule "source rows must be eligible training rows" was stricter than intended: it required the source bin to be tracked, which leaves only 504, 460 and 484 candidates in folds 2–4. Only the spikes of a source bin are used, so tracking there does not matter. New rule:
  1. Build the decoy and scrambled columns on the complete wake grid (`load_wake_grid`, same bin width): each lag is a shift in time, circular within each CV block's time span; then take the rows of the session's tracked windows.
  2. A training window is eligible if it is in the fold's `train_idx` (tracked, outside test block and guards) and every source bin it uses (the decoy lag and every scrambled lag) lies in the fold's training period: not in the test block and not within `cfg["splits"]["guard_s"]` of it, tracked or not. Derive the training period from the fold's block boundaries and the guard. Keep drawing the 720 windows once per (fold, seed) and sharing them across doses.
  3. Report eligible counts for all five folds under the full configuration (computing the counts needs no fitting; print them even in `--smoke`), and fail loudly if any fold has fewer than 720.
  4. Lag correlation: label the existing check `session_wide`, and add per-fold values on the sampled training rows and on the test windows (max |r| over the four cos/sin pairs). Do not change the lag.
- Unchanged: training-only unit subsets per fold, fold/seed spread, `paired_pooled`, `contrast_spread`.

## Interfaces
- Consumes: `tgml.data.load_wake_grid(nwb_path, bin_s) -> (counts, starts)`, `experiments.common`.
- Produces: same files as B6df, with full-config eligible counts and per-fold lag correlations in `h4_titration.json`.

## Scope
- May change: experiments/h4_titration.py
- Must not change: everything else.

## Done when
- [ ] `.venv/bin/python experiments/h4_titration.py --smoke` exits 0 in under 10 minutes, with zero training rows whose source bins fall in a test block or guard.
- [ ] Eligible counts for folds 0–4 are each ≥ 720 and appear in the JSON and the final message.
- [ ] Final message: the dose table and C4 before/after, the eligible counts, the per-fold lag correlations.

## Result (filled in by the receiver)

## Result — codex (implement), 2026-12-07 00:10, exit 0

**H4 can draw 720 distinct training windows in every fold.** Across all 20 full-configuration fold/seed draws, an independent verifier found **zero** decoy or scrambled source bins in a held-out block or guard.

The fixed 60-second lag passed the session-wide check, with maximum |r| **0.0353** over 8,600 observed angle pairs. All five test folds and 19 of 20 sampled training sets exceeded the 0.05 threshold. The table gives the maximum absolute correlation across the four cosine/sine pairs.

| Fold | Eligible windows | Sampled training max \|r\|, four seeds in order | Test max \|r\| |
|---:|---:|---|---:|
| 0 | 4,264 | 0.1413, 0.1081, 0.1228, 0.0848 | 0.2301 |
| 1 | 2,962 | 0.1940, 0.1875, 0.2070, 0.1350 | 0.1472 |
| 2 | 2,867 | 0.1190, 0.1590, 0.1037, 0.1658 | 0.1474 |
| 3 | 4,107 | 0.1486, 0.1654, 0.1534, 0.1090 | 0.1830 |
| 4 | 2,870 | 0.0820, 0.0753, 0.0409, 0.1210 | 0.1412 |

**Fold-0 smoke C4 increased from 26.615° [22.292°, 29.853°] to 31.698° [28.604°, 34.948°].** The verifier reproduced the updated estimate and interval from archived predictions. In the dose table, B is GRAE minus hybrid sector-balanced kNN error in degrees. Brackets give paired 95% block-bootstrap intervals.

| Dose | ρ before → after | B before [95% CI] | B after [95% CI] |
|---|---:|---:|---:|
| Baseline | 0 → 0 | 0.49 [0.23, 0.76] | 0.15 [−0.10, 0.38] |
| Untuned, 18 units | 0.213 → 0.213 | 0.41 [−0.05, 0.89] | −0.20 [−0.51, 0.17] |
| Decoy, 16 units | 0.498 → 0.572 | 0.04 [−0.43, 0.55] | 5.05 [3.65, 6.13] |
| Decoy, 31 units | 0.994 → 0.994 | 27.70 [23.50, 30.32] | 32.72 [29.68, 36.35] |
| Scrambled, 31 units | 1.001 → 1.001 | 1.08 [0.29, 1.69] | 1.02 [0.39, 1.57] |

**Files and checks.** The sole source edit was [h4_titration.py](/Users/qianxiuqi/Desktop/TGML_Final/experiments/h4_titration.py). The smoke run regenerated the [dose table](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h4_titration.csv), [JSON diagnostics](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h4_titration.json), predictions, contrasts, and [Figure 4](/Users/qianxiuqi/Desktop/TGML_Final/figures/smoke/fig4_titration.pdf).

- `.venv/bin/python experiments/h4_titration.py --smoke` exited 0 in **9.96 s** for 15 fits. An independent five-fold smoke run exited 0 in **36.37 s** for 75 fits.
- `.venv/bin/pytest -q -p no:cacheprovider` passed **128 tests**. Three temporary regression tests failed before the edit and passed afterward.

The full configuration was checked through sampling. All reported model fits used smoke settings. No open implementation questions.
_Full log: .agents/handoffs/logs/B6dg-codex-implement-20261207-000642.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24ee5-a471-7453-9a0b-2a290d4e5312_

## Result — codex (review), 2026-12-07 00:13, exit 0

**H4 can sample 720 distinct training windows in every fold.** An independent reconstruction from the raw NWB file matched every shifted spike column. Across all 20 full-configuration fold/seed draws, all six doses shared the same 720 targets, with **zero decoy or scrambled source bins in a test block, validation block, or guard**.

**Findings**

1. The fixed 60-second lag met the 0.05 correlation criterion session-wide, with maximum |r| **0.0353** over 8,600 observed angle pairs. It exceeded 0.05 in **all five test folds and 19 of 20 training draws**. The decoy therefore retains a measurable association with head direction within the folds used to score C4. Report the fold values alongside C4 and retain the registered lag. [Proposal criterion](/Users/qianxiuqi/Desktop/TGML_Final/docs/proposal.md:133) · [Fold diagnostics](/Users/qianxiuqi/Desktop/TGML_Final/experiments/h4_titration.py:210)
2. Two training correlations were transcribed incorrectly in the implementation report. Use **0.1539** for fold 3, seed 7841, and **0.1209** for fold 4, seed 8843. The H4 code produced both values correctly. Both exceed 0.05. [B6dg.md:43](/Users/qianxiuqi/Desktop/TGML_Final/.agents/handoffs/B6dg.md:43) · [B6dg.md:44](/Users/qianxiuqi/Desktop/TGML_Final/.agents/handoffs/B6dg.md:44)

| Fold | Eligible windows | Training max \|r\| by seed index 0–3 | Test max \|r\| |
|---:|---:|---|---:|
| 0 | 4,264 | 0.1413, 0.1081, 0.1228, 0.0848 | 0.2301 |
| 1 | 2,962 | 0.1940, 0.1875, 0.2070, 0.1350 | 0.1472 |
| 2 | 2,867 | 0.1190, 0.1590, 0.1037, 0.1658 | 0.1474 |
| 3 | 4,107 | 0.1486, 0.1539, 0.1534, 0.1090 | 0.1830 |
| 4 | 2,870 | 0.0820, 0.0753, 0.0409, 0.1209 | 0.1412 |

**Fold-0 smoke C4 rose from 26.615° [22.292°, 29.853°] to 31.698° [28.604°, 34.948°].** Replaying the prior tracked-source rule reproduced the before values. The delegated verifier independently recovered all five current dose estimates and C4 from 1,840 archived test predictions using a paired 20-second block bootstrap. B is GRAE minus hybrid sector-balanced kNN error in degrees. Brackets give 95% intervals. [Dose table](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h4_titration.csv) · [Predictions](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h4_predictions.npz)

| Dose | ρ before → after | B before [95% CI] | B after [95% CI] |
|---|---:|---:|---:|
| Baseline | 0 → 0 | 0.493 [0.228, 0.763] | 0.148 [−0.105, 0.381] |
| Untuned, 18 units | 0.213 → 0.213 | 0.415 [−0.048, 0.894] | −0.202 [−0.505, 0.166] |
| Decoy, 16 units | 0.498 → 0.572 | 0.044 [−0.434, 0.546] | 5.048 [3.649, 6.127] |
| Decoy, 31 units | 0.994 → 0.994 | 27.697 [23.499, 30.316] | 32.720 [29.677, 36.351] |
| Scrambled, 31 units | 1.001 → 1.001 | 1.082 [0.285, 1.687] | 1.021 [0.385, 1.569] |

**Commands and files.** `.venv/bin/python experiments/h4_titration.py --smoke` exited 0 in **11.55 seconds** for 15 fits. All 50 archived arrays matched across reruns. A separate five-fold smoke run completed 75 fits in **36.75 seconds**. `.venv/bin/pytest -q -p no:cacheprovider` passed **128 tests**. Verification regenerated the smoke tables, diagnostics, predictions, contrasts, and Figure 4. The H4 source fingerprint matched before and after. [JSON diagnostics](/Users/qianxiuqi/Desktop/TGML_Final/results/smoke/h4_titration.json) · [Figure 4](/Users/qianxiuqi/Desktop/TGML_Final/figures/smoke/fig4_titration.pdf)

No open implementation questions. Full-configuration verification covered sampling and lag diagnostics. The full-run C4 estimate and its fold spread await full-setting model fits.

VERDICT: pass-with-notes
_Full log: .agents/handoffs/logs/B6dg-codex-review-20261207-001026.jsonl_
_Codex conversation (not listed in the app): codex resume 01a24ee9-0eb5-78d3-9566-da218e3cd7f2_
