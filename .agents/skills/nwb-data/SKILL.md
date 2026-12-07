---
name: nwb-data
description: How to read Mouse32-140822.nwb with h5py and turn it into 200 ms wake and REM windows — HDF5 paths, units, epoch tags, tracking gaps, and the numbers a correct loader must reproduce. Use for any code that touches data/raw/ or tgml.data.
---

# Reading the head-direction NWB file

> **Customize:** if you add a second session, add its expected numbers to the
> table at the bottom; the loader tests check against it.

Reference implementation: `feasibility_probe/probe_hd_dataset.py`
(`load_nwb`, `make_windows`, `count_matrix`). Reuse its logic in
`src/tgml/data.py`; do not import from `feasibility_probe/` (it is frozen).

## HDF5 paths (h5py only; no pynwb or pynapple needed)

| What | Path | Notes |
| --- | --- | --- |
| Spike times | `units/spike_times` + `units/spike_times_index` | Ragged: unit u spans `st[idx[u-1]:idx[u]]` (idx[-1] = 0). Seconds. Sort each unit. |
| Unit location | `units/location` | bytes; decode. Labels: `adn` (31 units), `thalamus` (18 units). Map `thalamus` → `"other"`. |
| Shank group | `units/group` | int |
| Head angle | `acquisition/CompassDirection/ry/data`, `.../timestamps` | radians in [0, 2π), 39.06 Hz, no NaN |
| Epochs | `intervals/epochs` (`start_time`, `stop_time`, `tags` + `tags_index`) | one `wake` epoch 8812.3–10771.3 s; two `sleep` epochs |
| REM / SWS | `intervals/rem`, `intervals/sws` | 29 REM intervals (42.75 min); 44 SWS intervals (206.7 min) |

## Windowing (frozen)

- 200 ms windows anchored at the wake epoch start; window i covers
  `[t0 + 0.2 i, t0 + 0.2 (i+1))`.
- Keep a window only if it holds **≥ 3 tracking samples**. Tracking dropouts
  are missing timestamps, not NaN: 64 gaps > 2 frames, 130.7 s in total,
  longest 8.55 s.
- Window angle θ = circular mean of the samples inside it, in [0, 2π).
- Angular head velocity: wrapped frame differences divided by dt, averaged in
  the window, skipping frame pairs with dt ≥ 2 × median dt (a gap; same
  convention as the probe: keep only dt < 2 × median dt).
- Counts: `np.diff(np.searchsorted(spikes, edges))` per unit.
- REM windows: 200 ms windows inside each REM interval, no tracking needed.
- Nothing is smoothed or interpolated across a tracking gap.

## Numbers a correct loader reproduces

| Quantity | Value |
| --- | --- |
| Wake duration | 1,959.0 s (32.65 min) |
| 200 ms wake windows, all | 9,794 |
| … with ≥ 3 tracking samples | **9,176** |
| Units | 49 = 31 `adn` + 18 other |
| REM windows (200 ms) | 12,825 |
| Most/least visited 30° sector | 2.95 : 1 over the session |
| Head-angle autocorrelation < 1/e | 6.4 s |

## Pitfalls

- Bytes vs str: every string dataset needs `.decode()`.
- Do not take θ from the nearest sample; use the circular mean.
- Do not use `np.mean` on angles anywhere.
- The file is 36.6 MB; load it once per process and pass arrays around.
