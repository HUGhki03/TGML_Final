# Feasibility probe: how much of the ADn population geometry is head-direction geometry?

Date: 2026-12-06. Status: **exploratory**. One animal, one session, one seed; several analysis
choices were made after looking at the same data (listed at the bottom). Use these numbers to
plan the project, not as results.

## What is here

| File | Content |
|---|---|
| `probe_hd_dataset.py` | One script, checks A to I (argparse, fixed seeds, reads the NWB with h5py only) |
| `probe_results.json` | Output of the script with default arguments (seed 0), written 2026-12-06 |
| `README.md` | This note |

Data: `Mouse32-140822.nwb`, the public file used by the pynapple head-direction tutorial,
https://osf.io/jb2gd/download (36,589,592 bytes, sha256
`1a919a033305b8f58b5c3e217577256183b14ed5b436d9c70989dee6dafe0f35`). The file is not stored in this
folder.

## How to run

```bash
python3.12 -m venv venv
venv/bin/pip install numpy scipy scikit-learn h5py ripser dreimac
mkdir hd_data && curl -L -o hd_data/Mouse32-140822.nwb https://osf.io/jb2gd/download
venv/bin/python -I probe_hd_dataset.py --nwb hd_data/Mouse32-140822.nwb --out probe_results.json
```

About 7 minutes on a laptop (almost all of it is the persistent-homology shuffles; `--ph-null 10`
gives a 2.5 minute smoke test, `--no-dreimac` skips the circular coordinate). Versions used:
Python 3.12.7, numpy 2.5.5, scipy 1.18.1, scikit-learn 1.9.1, h5py 3.16.0, ripser 0.6.15,
dreimac 0.3.0. Options: `--seed`, `--tuning-shuffles` (2000), `--ph-null` (100), `--landmarks`
(1000), `--surrogates` (20).

## Checks and headline numbers (all in `probe_results.json`)

| Key | Check | Headline |
|---|---|---|
| `A_inventory` | units, epochs, behaviour | 49 units: 31 `adn`, 18 `thalamus`. Wake 32.65 min between two sleep epochs (146.87 and 187.56 min); REM 29 intervals, 42.75 min; SWS 44 intervals, 206.7 min. Only behavioural series: head angle `ry`, radians, 39.06 Hz, 0 NaN, but 64 tracking gaps (130.7 s). No x/z position, so no running speed. |
| `B_reproduce` | proposal numbers | Wake 1959.0 s = 32.65 min; 9,794 windows of 200 ms, 9,176 with at least 3 tracking samples; 31 ADn units. All three match the first proposal. |
| `C_occupancy` | natural occupancy | Sector fractions 5.0% to 14.9%, max/min 2.95 (5.51 inside the train block). Smallest train sector has 179 windows, so 78 per sector is feasible. |
| `D_tuning` | single-unit tuning | 28 of 31 ADn units pass p < 0.01 on both mean vector length and Skaggs information (2000 circular-shift shuffles, shift >= 20 s); 27 after Bonferroni. 0 of 18 non-ADn units pass both. |
| `E_hd_variance` | variance explained by head direction | Later-time test block: pooled R2 0.66 on sqrt counts (0.39 with units equally weighted, median unit 0.46); 83% of supra-Poisson raw-count variance. PCs 1 to 3 hold 39% of variance and are 80 to 87% head direction; PCs 6 and beyond are below 6%. |
| `F_non_hd` | what is left | AHV, AHV x angle, session time and the other thalamic units explain about 0% of the residual (cross-validated). The shared part of the residual is about 10% of normalised residual variance, lies mostly along the ring tangent and gain directions, and is autocorrelated over seconds. |
| `F2_non_adn_units` | the 18 other units | No head-direction tuning (pooled CV R2 -0.005), one weak shared dimension. In the mixed 49-unit population the head-direction share of variance drops from 0.38 to 0.24. |
| `G_topology` | persistent homology, circular coordinate | Raw pipeline (6 PCs, 1000 maxmin landmarks): longest H1 bar beats the shuffle null (1.34 vs 0.71 +/- 0.07) but is not unique (first/second 1.005). With a kNN density filter one loop dominates (first/second 2.58, null max 1.17). The dreimac coordinate winds once around the ring but is strongly non-uniform: 44 deg error with rotation and reflection only, 13 deg after a lookup learned on the train block. |
| `H_sleep` | sleep | REM 12,825 and SWS 62,010 windows of 200 ms. The same homology pipeline finds no dominant loop in either. Wake tuning curves still fit REM population vectors (0.45 nats per spike over a rate-only model, shuffle -0.17; wake 0.82); SWS is much weaker at 200 ms. |
| `I_decoding` | decoding ceiling | Bayesian Poisson decoder, 31 ADn units, train to later test block: 9.64 deg mean, 7.83 deg median, 9.60 deg sector-balanced (first proposal: 10.70 deg). With the 720-window designs: 9.88 deg balanced, 10.33 deg (9.75 to 10.98) at 13:1. Linear cos/sin ridge: 12.99 deg. |

## Read before quoting any number

- One mouse, one 32.65 min wake session. Head angle decorrelates in about 6.4 s, so 9,176 windows
  are on the order of 150 independent samples.
- Everything is at 200 ms. The head-direction share of total variance depends on bin width,
  because Poisson noise dominates short bins; the supra-Poisson fraction is the less bin-dependent figure.
- The chronological split is 60/20/20 of valid windows with the first 2 s of the validation and
  test blocks dropped. The first proposal does not state its guard convention, so block sizes may
  differ by a few windows.
- The first proposal does not say which windows trained its Poisson reference decoder; the 10.70
  deg figure is compared here with three training sets, none of which is guaranteed to be the same.
- Persistent-homology p-values are bounded below by 1 / (1 + number of shuffles): 0.0099 for the
  base variant, 0.024 for the other wake variants, 0.032 for sleep.
- The independent-Poisson surrogate has no bursting, no refractoriness and no head movement inside
  a window. It is a reference for shared structure, not a model of the neurons.
- Tangent-aligned residual variance cannot separate a real offset of the represented angle from
  error in the tracked angle.
- Thresholds such as MVL >= 0.3 or split-half r >= 0.75 are descriptive choices of this probe.

## Order of analysis

The five homology variants were fixed before any was run, and all are reported. Added after
seeing first results on the same data: the circular coordinate on the density-filtered cloud
(dreimac refused the full cloud; that attempt is still in the JSON), the normalised-residual view
with tangent and gain projections and autocorrelations in check F, harmonic orders above 6, check
F2, and the wake-ring-model statistics on sleep. The script docstring was edited after the JSON
was written; no executable line changed.
