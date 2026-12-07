#!/usr/bin/env python3
"""
probe_hd_dataset.py -- exploratory feasibility probe of the public Mouse32-140822 NWB
recording (pynapple head-direction tutorial data, https://osf.io/jb2gd/download).

Written 2026-12-06. Every number this script produces is EXPLORATORY: one animal, one
session, one seed, analysis choices made on the same data that are reported.

Question: how much of the anterodorsal-thalamic (ADn) population geometry is
head-direction (HD) geometry?

Checks (keys of the output JSON)
  A_inventory        units / location labels, epochs, behavioural variables
  B_reproduce        wake duration, 200 ms windows, number of ADn units
  C_occupancy        natural HD occupancy over twelve 30-degree sectors
  D_tuning           per-unit HD tuning, mean vector length, Skaggs information, shuffles
  E_hd_variance      how much single-unit / population variance HD explains
  F_non_hd           what explains the residual (AHV, gain, drift), Poisson surrogates
  F2_non_adn_units   the 18 non-ADn units as real non-HD activity; the mixed 49-unit population
  G_topology         persistent homology of wake population vectors + shuffle null,
                     circular coordinate (dreimac) versus measured head angle
  H_sleep            REM / SWS durations, window counts, persistent homology, wake ring model on sleep
  I_decoding         Bayesian Poisson decoder and linear cos/sin ridge decoder

Usage
  python -I probe_hd_dataset.py --nwb /path/to/Mouse32-140822.nwb --out probe_results.json

Only h5py is used to read the file (no pynwb / pynapple needed).

Analysis history (so that nothing here is mistaken for a pre-registered test)
  * The five persistent-homology variants in check G were fixed before any of them was run.
  * Added AFTER seeing first results, on the same data:
      - the circular coordinate on the density-filtered cloud (the full-cloud run was refused
        by dreimac and is still reported),
      - the 'normalised' residual view, the ring tangent / gain projections and the residual
        autocorrelations in check F (the first z-unit view showed a flat residual spectrum),
      - harmonic orders up to 12 (least squares) / 8 (Poisson GLM) instead of 6,
      - check F2 and the wake-ring-model statistics on sleep in check H.
  * This docstring was edited after probe_results.json was written; no executable line changed.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import traceback
import warnings
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse
from scipy.spatial.distance import pdist

TWO_PI = 2.0 * np.pi
WIDTH = 0.2            # s, window width used by the proposal
MIN_TRACK = 3          # minimum number of tracking samples per window
N_SECTORS = 12         # 30-degree sectors
GUARD = 2.0            # s, guard between chronological blocks
MIN_SHIFT_S = 20.0     # s, minimum circular shift in every shuffle


# --------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------
def _s(x):
    return x.decode() if isinstance(x, bytes) else str(x)


def wrap(x):
    """wrap to (-pi, pi]"""
    return (np.asarray(x) + np.pi) % TWO_PI - np.pi


def circ_mean(a):
    return float(np.arctan2(np.sin(a).mean(), np.cos(a).mean()) % TWO_PI)


def abs_err_deg(a, b):
    return np.abs(np.rad2deg(wrap(np.asarray(a) - np.asarray(b))))


def harmonics(theta, K):
    """[1, cos(k theta), sin(k theta) for k = 1..K]"""
    cols = [np.ones_like(theta)]
    for k in range(1, K + 1):
        cols += [np.cos(k * theta), np.sin(k * theta)]
    return np.column_stack(cols)


def r2(y, yhat, axis=0):
    sse = ((y - yhat) ** 2).sum(axis)
    sst = ((y - y.mean(axis, keepdims=True)) ** 2).sum(axis)
    return 1.0 - sse / np.maximum(sst, 1e-12)


def sector_of(theta):
    return np.minimum((np.asarray(theta) % TWO_PI) // (TWO_PI / N_SECTORS), N_SECTORS - 1).astype(int)


def sector_balanced_mae(err_deg, theta_true):
    sec = sector_of(theta_true)
    per = [float(err_deg[sec == s].mean()) if np.any(sec == s) else float("nan") for s in range(N_SECTORS)]
    return float(np.nanmean(per)), per


def jsonable(o, nd=6):
    if isinstance(o, dict):
        return {str(k): jsonable(v, nd) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v, nd) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist(), nd)
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer, int)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        if not np.isfinite(f):
            return None
        return float(f"{f:.{nd}g}")
    return o


# --------------------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------------------
def load_nwb(path):
    d = {}
    with h5py.File(path, "r") as f:
        d["identifier"] = _s(f["identifier"][()])
        d["session_description"] = _s(f["session_description"][()])
        d["unit_columns"] = [_s(c) for c in f["units"].attrs.get("colnames", [])]
        d["loc"] = np.array([_s(x) for x in f["units/location"][:]])
        d["group"] = f["units/group"][:].astype(int)
        idx = f["units/spike_times_index"][:].astype(np.int64)
        st = f["units/spike_times"][:]
        d["spikes"] = [np.sort(st[a:b]) for a, b in zip(np.r_[0, idx[:-1]], idx)]
        iv = {}
        for name in f["intervals"]:
            g = f["intervals"][name]
            tags_flat = [_s(x) for x in g["tags"][:]] if "tags" in g else []
            if "tags_index" in g:
                ti = g["tags_index"][:].astype(int)
                tags = [tags_flat[a:b] for a, b in zip(np.r_[0, ti[:-1]], ti)]
            else:
                tags = [[t] for t in tags_flat]
            iv[name] = dict(start=g["start_time"][:].astype(float), stop=g["stop_time"][:].astype(float), tags=tags)
        d["intervals"] = iv
        series = []

        def visit(name, obj):
            if isinstance(obj, h5py.Group) and "data" in obj and "neurodata_type" in obj.attrs:
                series.append(dict(path=obj.name, neurodata_type=_s(obj.attrs["neurodata_type"]),
                                   shape=list(obj["data"].shape), unit=_s(obj["data"].attrs.get("unit", ""))))

        for top in ("acquisition", "processing", "stimulus", "analysis"):
            if top in f:
                f[top].visititems(visit)
        d["series"] = series
        ry = f["acquisition/CompassDirection/ry"]
        d["ang"] = ry["data"][:].astype(float)
        d["ang_t"] = ry["timestamps"][:].astype(float)
        d["ang_unit"] = _s(ry["data"].attrs.get("unit", ""))
    return d


def wake_interval(d):
    ep = d["intervals"]["epochs"]
    for a, b, tg in zip(ep["start"], ep["stop"], ep["tags"]):
        if "wake" in tg:
            return float(a), float(b)
    raise RuntimeError("no wake epoch found")


def count_matrix(spikes, edges):
    """spike counts per [edges[i], edges[i+1]) for every unit -> (n_bins, n_units)"""
    C = np.empty((len(edges) - 1, len(spikes)), dtype=np.float64)
    for u, s in enumerate(spikes):
        C[:, u] = np.diff(np.searchsorted(s, edges, side="left"))
    return C


def make_windows(d, t0, t1, width=WIDTH, min_track=MIN_TRACK):
    """200 ms windows anchored at t0; keep windows with >= min_track tracking samples."""
    n = int(np.floor((t1 - t0) / width + 1e-9))
    edges = t0 + width * np.arange(n + 1)
    at, a = d["ang_t"], d["ang"]
    b = np.floor((at - t0) / width).astype(int)
    ok = (b >= 0) & (b < n) & np.isfinite(a)
    ntrack = np.bincount(b[ok], minlength=n)
    sn = np.bincount(b[ok], weights=np.sin(a[ok]), minlength=n)
    cs = np.bincount(b[ok], weights=np.cos(a[ok]), minlength=n)
    theta = np.arctan2(sn, cs) % TWO_PI
    # angular head velocity: wrapped frame-to-frame differences, averaged inside the window
    dt = np.diff(at)
    med = np.median(dt)
    da = wrap(np.diff(a))
    good = (dt < 2 * med) & np.isfinite(da)
    mid = 0.5 * (at[1:] + at[:-1])
    bm = np.floor((mid - t0) / width).astype(int)
    g = good & (bm >= 0) & (bm < n)
    num = np.bincount(bm[g], weights=(da / dt)[g], minlength=n)
    den = np.bincount(bm[g], minlength=n)
    ahv = np.where(den > 0, num / np.maximum(den, 1), np.nan)
    valid = ntrack >= min_track
    C = count_matrix(d["spikes"], edges)
    return dict(n_total=n, edges=edges, ntrack=ntrack, valid=valid, bin_index=np.where(valid)[0],
                t=edges[:-1][valid], theta=theta[valid], ahv=ahv[valid], counts=C[valid])


def chrono_split(win_t, fracs=(0.6, 0.2), guard=GUARD):
    """chronological 60/20/20 by window index; the first `guard` s of val and test are dropped"""
    n = len(win_t)
    i1, i2 = int(np.floor(fracs[0] * n)), int(np.floor((fracs[0] + fracs[1]) * n))
    idx = np.arange(n)
    tr, va, te = idx[:i1], idx[i1:i2], idx[i2:]
    va = va[win_t[va] >= win_t[i1] + guard]
    te = te[win_t[te] >= win_t[i2] + guard]
    return tr, va, te


def interleaved_folds(win_t, width=WIDTH, n_chunks=20, n_folds=5, guard=GUARD):
    """contiguous chunks assigned to folds in rotation; training windows within `guard` s of
    a held-out chunk are dropped. Lets slow drift be interpolated, unlike the chronological split."""
    n = len(win_t)
    chunk = np.minimum((np.arange(n) * n_chunks) // n, n_chunks - 1)
    fold = chunk % n_folds
    splits = []
    for f in range(n_folds):
        te = np.where(fold == f)[0]
        trm = fold != f
        for c in np.unique(chunk[te]):
            m = chunk == c
            a, b = win_t[m][0], win_t[m][-1] + width
            trm &= ~((win_t + width > a - guard) & (win_t < b + guard))
        splits.append((np.where(trm)[0], te))
    return splits


# --------------------------------------------------------------------------------------
# A, B, C
# --------------------------------------------------------------------------------------
def check_A(d):
    out = {}
    loc, grp = d["loc"], d["group"]
    labels, counts = np.unique(loc, return_counts=True)
    out["n_units"] = len(loc)
    out["unit_table_columns"] = d["unit_columns"]
    out["units_per_location_label"] = dict(zip(labels.tolist(), counts.tolist()))
    out["shank_group_by_location"] = {l: sorted(set(grp[loc == l].tolist())) for l in labels}
    out["units_per_shank_group"] = {int(g): {l: int(((grp == g) & (loc == l)).sum()) for l in labels if ((grp == g) & (loc == l)).any()}
                                    for g in sorted(set(grp.tolist()))}
    out["total_spikes"] = int(sum(len(s) for s in d["spikes"]))
    iv = d["intervals"]
    ep = iv["epochs"]
    out["epochs"] = [dict(tag="/".join(tg), start_s=a, stop_s=b, duration_min=(b - a) / 60)
                     for a, b, tg in zip(ep["start"], ep["stop"], ep["tags"])]
    out["interval_tables"] = {}
    for name, v in iv.items():
        dur = v["stop"] - v["start"]
        out["interval_tables"][name] = dict(n_intervals=len(dur), total_s=dur.sum(), total_min=dur.sum() / 60,
                                            min_s=dur.min(), median_s=np.median(dur), max_s=dur.max())
    w0, w1 = wake_interval(d)
    for name in ("rem", "sws"):
        if name in iv:
            st, sp = iv[name]["start"], iv[name]["stop"]
            out["interval_tables"][name]["min_before_wake"] = float((sp - st)[sp <= w0].sum() / 60)
            out["interval_tables"][name]["min_after_wake"] = float((sp - st)[st >= w1].sum() / 60)
            out["interval_tables"][name]["min_overlapping_wake"] = float(
                np.clip(np.minimum(sp, w1) - np.maximum(st, w0), 0, None).sum() / 60)
    at, a = d["ang_t"], d["ang"]
    dt = np.diff(at)
    med = float(np.median(dt))
    gaps = dt[dt > 2 * med]
    out["behaviour"] = dict(
        all_time_series_in_file=d["series"],
        head_angle=dict(path="acquisition/CompassDirection/ry", unit=d["ang_unit"], n_samples=len(a),
                        t_first_s=at[0], t_last_s=at[-1], median_dt_s=med, sampling_rate_hz=1 / med,
                        nan_fraction=float(np.isnan(a).mean()), min=float(np.nanmin(a)), max=float(np.nanmax(a)),
                        n_gaps_gt_2dt=len(gaps), total_gap_s=float(gaps.sum()), longest_gap_s=float(gaps.max()) if len(gaps) else 0.0,
                        note="tracking dropouts are stored as missing samples (timestamp gaps), not as NaN"),
        xz_position_available=bool(any("position" in s["path"].lower() or s["path"].split("/")[-1] in ("x", "z", "y")
                                       for s in d["series"])),
    )
    out["behaviour"]["running_speed_computable"] = out["behaviour"]["xz_position_available"]
    rates_all = np.array([len(s) for s in d["spikes"]]) / (max(s[-1] for s in d["spikes"] if len(s)) - 0.0)
    wake_n = np.array([np.sum((s >= w0) & (s < w1)) for s in d["spikes"]])
    out["wake_rate_hz_by_label"] = {l: dict(median=float(np.median((wake_n / (w1 - w0))[loc == l])),
                                            min=float(((wake_n / (w1 - w0))[loc == l]).min()),
                                            max=float(((wake_n / (w1 - w0))[loc == l]).max())) for l in labels}
    out["session_rate_hz_median_all_units"] = float(np.median(rates_all))
    return out


def check_B(d, W):
    w0, w1 = wake_interval(d)
    pts = d["intervals"].get("position_time_support")
    out = dict(
        wake_epoch_s=[w0, w1], wake_epoch_duration_s=w1 - w0, wake_epoch_duration_min=(w1 - w0) / 60,
        position_time_support_duration_min=float((pts["stop"] - pts["start"]).sum() / 60) if pts else None,
        n_adn_units=int((d["loc"] == "adn").sum()),
        window_width_s=WIDTH, bin_anchor="start of the wake epoch; floor((stop-start)/0.2) bins",
        n_windows_total=W["n_total"],
        n_windows_ge_k_tracking_samples={k: int((W["ntrack"] >= k).sum()) for k in (1, 2, 3, 4, 5)},
        n_windows_used=int(W["valid"].sum()),
        proposal_claims=dict(wake_min=32.65, n_windows=9176, n_adn=31),
    )
    out["matches_proposal"] = dict(wake_min=bool(abs(out["wake_epoch_duration_min"] - 32.65) < 0.005),
                                   n_windows=bool(out["n_windows_used"] == 9176), n_adn=bool(out["n_adn_units"] == 31))
    if pts:
        p0 = float(pts["start"][0]); p1 = float(pts["stop"][0])
        n = int(np.floor((p1 - p0) / WIDTH + 1e-9))
        b = np.floor((d["ang_t"] - p0) / WIDTH).astype(int)
        nt = np.bincount(b[(b >= 0) & (b < n)], minlength=n)
        out["alt_anchor_position_time_support"] = dict(n_windows_total=n, n_windows_ge_3=int((nt >= 3).sum()))
    tr, va, te = chrono_split(W["t"])
    out["chronological_split"] = dict(rule="60/20/20 of valid windows by index; first 2 s of val and of test dropped",
                                      n_train=len(tr), n_val=len(va), n_test=len(te),
                                      train_span_s=[float(W["t"][tr][0]), float(W["t"][tr][-1] + WIDTH)],
                                      val_span_s=[float(W["t"][va][0]), float(W["t"][va][-1] + WIDTH)],
                                      test_span_s=[float(W["t"][te][0]), float(W["t"][te][-1] + WIDTH)])
    return out


def check_C(W):
    th, t = W["theta"], W["t"]
    sec = sector_of(th)
    cnt = np.bincount(sec, minlength=N_SECTORS)
    tr, va, te = chrono_split(t)
    out = dict(sector_edges_deg=[30 * i for i in range(N_SECTORS + 1)],
               counts=cnt, fraction=cnt / cnt.sum(), max_over_min=float(cnt.max() / cnt.min()),
               max_sector=int(cnt.argmax()), min_sector=int(cnt.argmin()),
               entropy_bits=float(-(cnt / cnt.sum() * np.log2(cnt / cnt.sum())).sum()), max_entropy_bits=float(np.log2(N_SECTORS)))
    for name, ix in (("train", tr), ("val", va), ("test", te)):
        c = np.bincount(sec[ix], minlength=N_SECTORS)
        out[f"{name}_counts"] = c
        out[f"{name}_max_over_min"] = float(c.max() / max(c.min(), 1))
    out["train_min_sector_count"] = int(out["train_counts"].min())
    out["design_720_feasible"] = dict(needs_per_sector=78, ok=bool(out["train_counts"].min() >= 78))
    # behaviour statistics that matter for 200 ms windows
    ahv = np.rad2deg(W["ahv"][np.isfinite(W["ahv"])])
    out["abs_ahv_deg_per_s"] = dict(median=float(np.median(np.abs(ahv))), p90=float(np.quantile(np.abs(ahv), 0.9)),
                                    p99=float(np.quantile(np.abs(ahv), 0.99)))
    out["angle_travel_within_window_deg"] = dict(median=float(np.median(np.abs(ahv)) * WIDTH), p90=float(np.quantile(np.abs(ahv), 0.9) * WIDTH),
                                                 p99=float(np.quantile(np.abs(ahv), 0.99) * WIDTH))
    # circular autocorrelation of head angle over exact window lags
    bi = W["bin_index"]
    full = np.full(bi.max() + 1, np.nan)
    full[bi] = th
    ac = {}
    tau = None
    for lag in (1, 2, 5, 10, 25, 50, 100, 250, 500):
        c = np.nanmean(np.cos(full[lag:] - full[:-lag]))
        ac[f"{lag * WIDTH:g}s"] = float(c)
    for lag in range(1, 1500):
        if np.nanmean(np.cos(full[lag:] - full[:-lag])) < np.exp(-1):
            tau = lag * WIDTH
            break
    out["head_angle_circular_autocorrelation"] = ac
    out["head_angle_decorrelation_time_s_1_over_e"] = tau
    out["effective_independent_samples_rough"] = float((W["t"][-1] - W["t"][0]) / (2 * tau)) if tau else None
    return out


# --------------------------------------------------------------------------------------
# D: single-unit tuning
# --------------------------------------------------------------------------------------
def tuning_metrics(sums, occ):
    """sums (nb, U) spikes per angle bin, occ (nb,) seconds -> rate, mvl, pd, info"""
    nb = len(occ)
    centers = (np.arange(nb) + 0.5) * TWO_PI / nb
    rate = sums / occ[:, None]
    p = occ / occ.sum()
    mean_rate = sums.sum(0) / occ.sum()
    z = (rate * np.exp(1j * centers)[:, None]).sum(0)
    mvl = np.abs(z) / np.maximum(rate.sum(0), 1e-12)
    pd = np.angle(z) % TWO_PI
    ratio = rate / np.maximum(mean_rate, 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(ratio > 0, ratio * np.log2(ratio), 0.0)
    info = (p[:, None] * term).sum(0)
    return rate, mvl, pd, info, mean_rate


def check_D(d, n_shuffles, seed, nb=36):
    rng = np.random.default_rng([seed, 4])
    at, a = d["ang_t"], d["ang"]
    N, U = len(at), len(d["spikes"])
    fdt = float(np.median(np.diff(at)))
    half = fdt / 2
    C = np.zeros((N, U), dtype=np.float64)
    for u, s in enumerate(d["spikes"]):
        s = s[(s >= at[0] - half) & (s <= at[-1] + half)]
        j = np.searchsorted(at, s)
        j0, j1 = np.clip(j - 1, 0, N - 1), np.clip(j, 0, N - 1)
        near = np.where(np.abs(s - at[j0]) <= np.abs(at[j1] - s), j0, j1)
        ok = np.abs(s - at[near]) <= half
        C[:, u] = np.bincount(near[ok], minlength=N)
    b = np.minimum((a % TWO_PI) // (TWO_PI / nb), nb - 1).astype(int)
    occ = np.bincount(b, minlength=nb) * fdt

    def sums_for(bins):
        B = sparse.csr_matrix((np.ones(N), (bins, np.arange(N))), shape=(nb, N))
        return np.asarray(B @ C)

    rate, mvl, pd, info, mean_rate = tuning_metrics(sums_for(b), occ)
    min_shift = int(np.ceil(MIN_SHIFT_S / fdt))
    null_mvl = np.empty((n_shuffles, U))
    null_info = np.empty((n_shuffles, U))
    for i in range(n_shuffles):
        sh = int(rng.integers(min_shift, N - min_shift))
        _, m_, _, i_, _ = tuning_metrics(sums_for(np.roll(b, sh)), occ)
        null_mvl[i], null_info[i] = m_, i_
    p_mvl = (1 + (null_mvl >= mvl).sum(0)) / (1 + n_shuffles)
    p_info = (1 + (null_info >= info).sum(0)) / (1 + n_shuffles)
    # split-half stability of the tuning curve
    h = N // 2
    stab = np.empty(U)
    for u in range(U):
        r1 = np.bincount(b[:h], weights=C[:h, u], minlength=nb) / np.maximum(np.bincount(b[:h], minlength=nb), 1)
        r2_ = np.bincount(b[h:], weights=C[h:, u], minlength=nb) / np.maximum(np.bincount(b[h:], minlength=nb), 1)
        stab[u] = np.corrcoef(r1, r2_)[0, 1] if r1.std() > 0 and r2_.std() > 0 else np.nan
    # tuning width (full width at half max of the 3-bin circularly smoothed curve, above baseline)
    sm = (np.roll(rate, 1, 0) + rate + np.roll(rate, -1, 0)) / 3
    fwhm = ((sm - sm.min(0)) >= 0.5 * (sm.max(0) - sm.min(0))).sum(0) * (360 / nb)
    loc = d["loc"]
    units = []
    for u in range(U):
        units.append(dict(unit=u, location=loc[u], shank_group=int(d["group"][u]), mean_rate_hz=mean_rate[u],
                          peak_rate_hz=rate[:, u].max(), pref_dir_deg=np.rad2deg(pd[u]), mvl=mvl[u],
                          skaggs_bits_per_spike=info[u], skaggs_minus_null_mean=info[u] - null_info[:, u].mean(),
                          null_mvl_p95=np.quantile(null_mvl[:, u], 0.95), null_info_p95=np.quantile(null_info[:, u], 0.95),
                          p_mvl=p_mvl[u], p_info=p_info[u], split_half_r=stab[u], fwhm_deg=float(fwhm[u])))
    summ = {}
    bonf = 0.05 / U
    for l in np.unique(loc):
        m = loc == l
        sig01 = (p_mvl < 0.01) & (p_info < 0.01)
        summ[l] = dict(
            n_units=int(m.sum()),
            n_sig_p01_info=int(((p_info < 0.01) & m).sum()), n_sig_p01_mvl=int(((p_mvl < 0.01) & m).sum()),
            n_sig_p01_both=int((sig01 & m).sum()),
            n_sig_bonferroni_both=int(((p_mvl < bonf) & (p_info < bonf) & m).sum()),
            n_sig_and_mvl_ge_0p3=int((sig01 & (mvl >= 0.3) & m).sum()),
            n_sig_and_mvl_ge_0p3_and_peak_ge_1hz=int((sig01 & (mvl >= 0.3) & (rate.max(0) >= 1.0) & m).sum()),
            n_sig_and_split_half_r_ge_0p75=int((sig01 & (stab >= 0.75) & m).sum()),
            mvl_quartiles=np.quantile(mvl[m], [0, 0.25, 0.5, 0.75, 1]),
            skaggs_quartiles=np.quantile(info[m], [0, 0.25, 0.5, 0.75, 1]),
            split_half_r_quartiles=np.nanquantile(stab[m], [0, 0.25, 0.5, 0.75, 1]),
            fwhm_deg_median=float(np.median(fwhm[m])),
            mean_rate_hz_quartiles=np.quantile(mean_rate[m], [0, 0.25, 0.5, 0.75, 1]),
            pref_dir_sector_counts_sig_units=np.bincount(sector_of(pd[m & sig01]), minlength=N_SECTORS),
        )
    out = dict(method=dict(resolution="tracking frames (%.4f s); spikes assigned to the nearest frame within half a frame" % fdt,
                           n_frames=N, n_angle_bins=nb, n_shuffles=n_shuffles,
                           shuffle="circular shift of the head-angle series against all spike trains, shift >= 20 s",
                           p_value="(1 + #null >= observed) / (1 + n_shuffles); smallest possible %.5f" % (1 / (1 + n_shuffles)),
                           bonferroni_threshold=bonf,
                           effect_size_thresholds="MVL >= 0.3, peak >= 1 Hz, split-half r >= 0.75 are descriptive choices of this probe, not literature criteria"),
               summary_by_location=summ, units=units)
    aux = dict(pd=pd, mvl=mvl, sig=(p_mvl < 0.01) & (p_info < 0.01), tuning_rate=rate)
    return out, aux


# --------------------------------------------------------------------------------------
# E: variance explained by head direction
# --------------------------------------------------------------------------------------
def fit_poisson_harm(theta, y, K, alpha=1e-4):
    """Poisson GLM, log link, harmonics 1..K. Returns a callable theta -> expected count."""
    from sklearn.linear_model import PoissonRegressor
    if y.sum() <= 0:
        return lambda th: np.full(len(np.atleast_1d(th)), 1e-6)
    m = PoissonRegressor(alpha=alpha, max_iter=1000, tol=1e-7)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(harmonics(theta, K)[:, 1:], y)
    return lambda th: np.maximum(m.predict(harmonics(np.atleast_1d(th), K)[:, 1:]), 1e-6)


def select_K_ols(theta, Y, tr, va, Ks=range(1, 13)):
    mse = np.empty((len(Ks), Y.shape[1]))
    for i, K in enumerate(Ks):
        coef, *_ = np.linalg.lstsq(harmonics(theta[tr], K), Y[tr], rcond=None)
        mse[i] = ((Y[va] - harmonics(theta[va], K) @ coef) ** 2).mean(0)
    return np.array(list(Ks))[mse.argmin(0)]


def predict_ols(theta, Y, tr, te, K_u):
    pred = np.zeros((len(te), Y.shape[1]))
    for K in np.unique(K_u):
        cols = np.where(K_u == K)[0]
        coef, *_ = np.linalg.lstsq(harmonics(theta[tr], K), Y[tr][:, cols], rcond=None)
        pred[:, cols] = harmonics(theta[te], K) @ coef
    return pred


def cv_predict_ols(theta, Y, splits, K_u):
    pred = np.full(Y.shape, np.nan)
    for tr, te in splits:
        pred[te] = predict_ols(theta, Y, tr, te, K_u)
    return pred


def check_E(W, adn, seed):
    from sklearn.decomposition import PCA
    from sklearn.metrics import mean_poisson_deviance
    theta, t = W["theta"], W["t"]
    raw = W["counts"][:, adn]
    S = np.sqrt(raw)
    tr, va, te = chrono_split(t)
    splits = interleaved_folds(t)
    out = dict(method=dict(
        units="ADn only (%d)" % raw.shape[1],
        chrono="fit on the first 60% (train), harmonic order K per unit chosen on the next 20% (val; K in 1..12 for the sqrt-count "
               "least-squares model, 1..8 for the Poisson GLM), scored on the last 20% (test)",
        interleaved="5-fold, 20 contiguous ~98 s chunks in rotation, 2 s guards; slow drift can be interpolated",
        r2="1 - SSE/SST with SST around the mean of the scored block"))
    # (1) sqrt counts, OLS on harmonics
    K_u = select_K_ols(theta, S, tr, va)
    pred_te = predict_ols(theta, S, tr, te, K_u)
    r2_u = r2(S[te], pred_te)
    sse = ((S[te] - pred_te) ** 2).sum(0)
    sst = ((S[te] - S[te].mean(0)) ** 2).sum(0)
    sst_trmean = ((S[te] - S[tr].mean(0)) ** 2).sum(0)
    mu, sd = S[tr].mean(0), S[tr].std(0) + 1e-12
    Zte, Zpred = (S[te] - mu) / sd, (pred_te - mu) / sd
    pred_cv = cv_predict_ols(theta, S, splits, K_u)
    r2_cv_u = r2(S, pred_cv)
    out["sqrt_counts_tuning_model"] = dict(
        harmonic_order_per_unit=K_u,
        chrono_test_r2_per_unit=r2_u, chrono_test_r2_median=float(np.median(r2_u)), chrono_test_r2_mean=float(r2_u.mean()),
        chrono_test_r2_min=float(r2_u.min()), chrono_test_r2_max=float(r2_u.max()),
        chrono_test_r2_pooled_variance_weighted=float(1 - sse.sum() / sst.sum()),
        chrono_test_r2_pooled_vs_train_mean_baseline=float(1 - sse.sum() / sst_trmean.sum()),
        chrono_test_r2_pooled_zscored_equal_weight=float(1 - ((Zte - Zpred) ** 2).sum() / ((Zte - Zte.mean(0)) ** 2).sum()),
        interleaved_cv_r2_per_unit=r2_cv_u, interleaved_cv_r2_median=float(np.median(r2_cv_u)),
        interleaved_cv_r2_pooled_variance_weighted=float(1 - ((S - pred_cv) ** 2).sum() / ((S - S.mean(0)) ** 2).sum()),
        interleaved_cv_r2_pooled_zscored_equal_weight=float(np.mean(r2_cv_u)),
        n_units_r2_gt_0p1_chrono=int((r2_u > 0.1).sum()), n_units_r2_gt_0p3_chrono=int((r2_u > 0.3).sum()),
    )
    # (2) raw counts: fraction of supra-Poisson variance explained by HD (Poisson GLM)
    U = raw.shape[1]
    Ks = list(range(1, 9))
    Kp = np.zeros(U, int)
    lam_te = np.zeros((len(te), U))
    for u in range(U):
        dev = []
        for K in Ks:
            f = fit_poisson_harm(theta[tr], raw[tr, u], K)
            dev.append(mean_poisson_deviance(raw[va, u], f(theta[va])))
        Kp[u] = Ks[int(np.argmin(dev))]
        lam_te[:, u] = fit_poisson_harm(theta[tr], raw[tr, u], Kp[u])(theta[te])
    lam_cv = np.zeros_like(raw)
    for trf, tef in splits:
        for u in range(U):
            lam_cv[tef, u] = fit_poisson_harm(theta[trf], raw[trf, u], Kp[u])(theta[tef])

    def supra(y, lam):
        var, mean, mse = y.var(0), y.mean(0), ((y - lam) ** 2).mean(0)
        expl = var - mean
        fev = np.where(expl > 0, 1 - (mse - mean) / np.where(expl > 0, expl, 1), np.nan)
        return dict(
            fano_factor_per_unit=var / mean, residual_fano_per_unit=mse / mean,
            fano_factor_median=float(np.median(var / mean)), residual_fano_median=float(np.median(mse / mean)),
            n_units_with_supra_poisson_variance=int((expl > 0).sum()),
            fev_per_unit=fev, fev_median=float(np.nanmedian(fev)),
            fev_pooled=float(1 - (mse - mean).sum() / expl.sum()),
            fraction_of_total_raw_variance_that_is_supra_poisson_pooled=float(expl.sum() / var.sum()),
            raw_r2_pooled=float(1 - mse.sum() / var.sum()),
        )

    out["raw_counts_supra_poisson"] = dict(
        definition="explainable = Var(y) - mean(y) (Poisson noise floor); FEV = 1 - (MSE - mean(y)) / (Var(y) - mean(y)); "
                   "residual Fano = MSE / mean(y) (1.0 means HD tuning + Poisson noise accounts for everything)",
        poisson_glm_harmonic_order_per_unit=Kp,
        chrono_test=supra(raw[te], lam_te), interleaved_cv=supra(raw, lam_cv))
    # (3) PCA of z-scored sqrt counts
    Ztr = (S[tr] - mu) / sd
    pca = PCA(svd_solver="full").fit(Ztr)
    ev = pca.explained_variance_ratio_
    Pte = pca.transform(Zte)
    Ptr = pca.transform(Ztr)
    te_var = Pte.var(0) / Pte.var(0).sum()
    rows = []
    r2_all3 = np.zeros(len(ev)); r2_all6 = np.zeros(len(ev))
    for K, store in ((3, r2_all3), (6, r2_all6)):
        coef, *_ = np.linalg.lstsq(harmonics(theta[tr], K), Ptr, rcond=None)
        store[:] = r2(Pte, harmonics(theta[te], K) @ coef)
    mu_all, sd_all = S.mean(0), S.std(0) + 1e-12
    Zall = (S - mu_all) / sd_all
    pca_all = PCA(svd_solver="full").fit(Zall)
    Pall = pca_all.transform(Zall)
    cv3 = r2(Pall, cv_predict_ols(theta, Pall, splits, np.full(Pall.shape[1], 3)))
    cv6 = r2(Pall, cv_predict_ols(theta, Pall, splits, np.full(Pall.shape[1], 6)))
    for i in range(10):
        rows.append(dict(pc=i + 1, train_var_frac=ev[i], test_var_frac=te_var[i],
                         chrono_test_r2_hd_k1to3=r2_all3[i], chrono_test_r2_hd_k1to6=r2_all6[i],
                         allwake_pca_var_frac=pca_all.explained_variance_ratio_[i],
                         interleaved_cv_r2_hd_k1to3=cv3[i], interleaved_cv_r2_hd_k1to6=cv6[i]))
    lam = pca.explained_variance_
    out["pca_zscored_sqrt_counts"] = dict(
        fit="z-score and PCA fitted on the train block; scored on the test block. Second set: PCA on all wake windows, interleaved CV",
        n_features=len(ev), train_var_frac_all=ev, cumulative_train_var_frac_top10=np.cumsum(ev)[:10],
        participation_ratio=float(lam.sum() ** 2 / (lam ** 2).sum()),
        n_pcs_for_50pct=int(np.searchsorted(np.cumsum(ev), 0.5) + 1), n_pcs_for_80pct=int(np.searchsorted(np.cumsum(ev), 0.8) + 1),
        top10=rows,
        hd_share_of_total_test_variance_k1to3=float((te_var * r2_all3).sum()),
        hd_share_of_total_test_variance_k1to6=float((te_var * r2_all6).sum()),
        hd_share_of_top2_pc_test_variance_k1to3=float((te_var[:2] * r2_all3[:2]).sum() / te_var[:2].sum()),
        hd_share_of_top6_pc_test_variance_k1to3=float((te_var[:6] * r2_all3[:6]).sum() / te_var[:6].sum()),
        hd_share_of_total_variance_interleaved_cv_k1to3=float((pca_all.explained_variance_ratio_ * cv3).sum()),
        hd_share_of_total_variance_interleaved_cv_k1to6=float((pca_all.explained_variance_ratio_ * cv6).sum()),
    )
    aux = dict(K_u=K_u, Kp=Kp, splits=splits, tr=tr, va=va, te=te)
    return out, aux


# --------------------------------------------------------------------------------------
# F: non-HD structure
# --------------------------------------------------------------------------------------
def cv_ridge_r2(X, Y, splits, alphas=np.logspace(-2, 4, 13)):
    """cross-validated ridge; X standardised on each training fold; returns per-target R2 and pooled R2"""
    from sklearn.linear_model import RidgeCV
    pred = np.full(Y.shape, np.nan)
    for tr, te in splits:
        m, s = X[tr].mean(0), X[tr].std(0) + 1e-12
        reg = RidgeCV(alphas=alphas).fit((X[tr] - m) / s, Y[tr])
        pred[te] = reg.predict((X[te] - m) / s)
    per = r2(Y, pred)
    pooled = 1 - ((Y - pred) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum()
    return per, float(pooled)


def _unit(A):
    return A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)


def ring_directions(theta, Z, K_u, offset):
    """tangent d(tuning)/d(theta) and multiplicative-gain direction of the fitted HD ring at every
    window, in z-scored sqrt-count space (tuning = per-unit harmonic fit on all windows). A gain
    change g scales sqrt-rates by sqrt(g), i.e. moves along (prediction + mean/sd). Not normalised."""
    n, U = Z.shape
    pred, tan = np.zeros((n, U)), np.zeros((n, U))
    for K in np.unique(K_u):
        cols = np.where(K_u == K)[0]
        X = harmonics(theta, K)
        dcols = [np.zeros_like(theta)]
        for k in range(1, K + 1):
            dcols += [-k * np.sin(k * theta), k * np.cos(k * theta)]
        coef, *_ = np.linalg.lstsq(X, Z[:, cols], rcond=None)
        pred[:, cols] = X @ coef
        tan[:, cols] = np.column_stack(dcols) @ coef
    return tan, pred + offset


def ring_shares(Rx, T, G, scale):
    """share of the variance of Rx along the unit tangent / unit gain direction of each window;
    also returns Rx with both directions projected out."""
    Th, Gh = _unit(T / scale), _unit(G / scale)
    Gp = _unit(Gh - (Gh * Th).sum(1, keepdims=True) * Th)
    a, bb = (Rx * Th).sum(1), (Rx * Gp).sum(1)
    tot = (Rx ** 2).sum(1).mean()
    g = (Rx * Gh).sum(1)
    return float((a ** 2).mean() / tot), float((g ** 2).mean() / tot), Rx - a[:, None] * Th - bb[:, None] * Gp, a, g


def lagged_autocorr(x, bin_index, lags):
    """autocorrelation at exact window lags (tracking gaps respected)"""
    full = np.full(bin_index.max() + 1, np.nan)
    full[bin_index] = x - x.mean()
    v = np.nanmean(full ** 2)
    return [float(np.nanmean(full[lag:] * full[:-lag]) / v) for lag in lags]


def hd_residual_summary(raw, theta, splits, K_u):
    """sqrt -> z-score (all windows) -> cross-validated HD prediction -> residual spectra.
    R  : residual in z-units (weakly tuned units dominate its variance)
    Rn : every unit's residual rescaled to unit variance (shared structure is visible here)"""
    S = np.sqrt(raw)
    sd = S.std(0) + 1e-12
    Z = (S - S.mean(0)) / sd
    pred = cv_predict_ols(theta, Z, splits, K_u)
    R = Z - pred
    sdR = R.std(0) + 1e-12
    Rn = (R - R.mean(0)) / sdR
    ev_full = np.sort(np.linalg.eigvalsh(np.cov(Z.T)))[::-1]
    w, V = np.linalg.eigh(np.cov(R.T))
    o = np.argsort(w)[::-1]
    wc, Vc = np.linalg.eigh(np.corrcoef(R.T))
    oc = np.argsort(wc)[::-1]
    T, G = ring_directions(theta, Z, K_u, S.mean(0) / sd)
    tan_z, gain_z, _, _, _ = ring_shares(R, T, G, 1.0)
    tan_n, gain_n, Rrem, tan_coef, gain_coef = ring_shares(Rn, T, G, sdR)
    ev_rem = np.sort(np.linalg.eigvalsh(np.corrcoef(Rrem.T)))[::-1]
    return dict(Z=Z, R=R, Rn=Rn, ev_full=ev_full, ev_res=w[o], V_res=V[:, o], ev_res_corr=wc[oc], V_res_corr=Vc[:, oc],
                ev_res_corr_after_ring_removal=ev_rem, tan_coef=tan_coef, gain_coef=gain_coef, pcn3=Rn @ Vc[:, oc[:3]],
                r2_hd=float(1 - (R ** 2).sum() / (Z ** 2).sum()),
                tangent_share_z=tan_z, gain_share_z=gain_z, tangent_share_n=tan_n, gain_share_n=gain_n)


def check_F(W, adn, other, K_u, Kp, splits, Dn_aux, seed, n_surrogates=20):
    from sklearn.preprocessing import SplineTransformer
    rng = np.random.default_rng([seed, 6])
    theta, t = W["theta"], W["t"]
    raw = W["counts"][:, adn]
    U = raw.shape[1]
    real = hd_residual_summary(raw, theta, splits, K_u)
    R, Rn, Z = real["R"], real["Rn"], real["Z"]
    total = real["ev_full"].sum()
    nres = 5
    PCs = (R - R.mean(0)) @ real["V_res"][:, :nres]
    PCn = Rn @ real["V_res_corr"][:, :nres]
    # covariates
    ahv = np.where(np.isfinite(W["ahv"]), W["ahv"], 0.0)
    tn = (t - t[0]) / (t[-1] - t[0])
    So = np.sqrt(W["counts"][:, other])
    Zo = (So - So.mean(0)) / (So.std(0) + 1e-12)
    H6 = harmonics(theta, 6)[:, 1:]
    cov = {
        "ahv [ahv, |ahv|, ahv^2]": np.column_stack([ahv, np.abs(ahv), ahv ** 2]),
        "ahv_x_hd [ahv*h_k(th) (anticipation / tangent shift) and ahv^2*h_k(th) (within-window blur), k=1..6]":
            np.column_stack([ahv[:, None] * H6, (ahv ** 2)[:, None] * H6]),
        "time_drift [cubic spline of session time, 8 knots]":
            SplineTransformer(n_knots=8, degree=3, include_bias=False).fit_transform(tn[:, None]),
        "time_x_hd [t*cos/sin(k th), k=1..3] (tuning drift)": tn[:, None] * harmonics(theta, 3)[:, 1:],
        "pop_rate_other_thalamus [mean z-scored sqrt count of the 18 non-ADn units] (external gain proxy)": Zo.mean(1, keepdims=True),
        "all_other_thalamus_units [18 z-scored sqrt counts] (external shared-activity proxy)": Zo,
        "pop_rate_ADn [mean z-scored sqrt count of the ADn units] (CIRCULAR: computed from the same activity)": Z.mean(1, keepdims=True),
        "hd_harmonics_k1to20 (sanity check, should be ~0 after HD removal)": harmonics(theta, 20)[:, 1:],
    }
    ext = [k for k in cov if not k.startswith("pop_rate_ADn") and not k.startswith("hd_harm") and not k.startswith("all_other")]
    cov["ALL_EXTERNAL [ahv, ahv_x_hd, time_drift, time_x_hd, pop_rate_other_thalamus]"] = np.column_stack([cov[k] for k in ext])
    table = {}
    for name, X in cov.items():
        per, _ = cv_ridge_r2(X, PCs, splits)
        _, pooled = cv_ridge_r2(X, R, splits)
        pern, _ = cv_ridge_r2(X, PCn, splits)
        _, pooledn = cv_ridge_r2(X, Rn, splits)
        table[name] = dict(n_features=X.shape[1], z_units_cv_r2_residual_pc1to5=per, z_units_cv_r2_pooled=pooled,
                           normalised_cv_r2_residual_pc1to5=pern, normalised_cv_r2_pooled=pooledn)
    out = dict(method=dict(
        residual="z-scored sqrt counts minus the interleaved-CV HD prediction (per-unit harmonic order from check E)",
        two_views="'z_units': residual as is (unit u carries 1 - R2_u of variance, so weakly tuned units dominate); "
                  "'normalised': every unit's residual rescaled to unit variance (shared structure among well-tuned units becomes visible)",
        folds="same interleaved 5-fold blocks with 2 s guards; ridge alpha by RidgeCV inside each training fold",
        note="residual PCA is fitted on all windows (unsupervised with respect to the covariates)"),
        running_speed="not computable: the file holds no x/z position, only head angle",
        n_windows_with_missing_ahv_imputed_zero=int((~np.isfinite(W["ahv"])).sum()),
        hd_cv_r2_zscored=real["r2_hd"],
        residual_variance_fraction_of_total=float(real["ev_res"].sum() / total),
        z_units_residual_pc_var_frac_of_residual=real["ev_res"][:10] / real["ev_res"].sum(),
        z_units_residual_pc_var_frac_of_total=real["ev_res"][:10] / total,
        z_units_residual_participation_ratio=float(real["ev_res"].sum() ** 2 / (real["ev_res"] ** 2).sum()),
        normalised_residual_pc_var_frac=real["ev_res_corr"][:10] / U,
        normalised_residual_participation_ratio=float(real["ev_res_corr"].sum() ** 2 / (real["ev_res_corr"] ** 2).sum()),
        covariates_explaining_residual=table)
    # noise correlations
    Cn = np.corrcoef(R.T)
    iu = np.triu_indices(U, 1)
    pd_adn, sig_adn = Dn_aux["pd"][adn], Dn_aux["sig"][adn]
    pair_sig = sig_adn[iu[0]] & sig_adn[iu[1]]
    dcos = np.cos(pd_adn[iu[0]] - pd_adn[iu[1]])
    out["noise_correlations"] = dict(
        mean_offdiag=float(Cn[iu].mean()), sd_offdiag=float(Cn[iu].std()), frac_positive=float((Cn[iu] > 0).mean()),
        min=float(Cn[iu].min()), max=float(Cn[iu].max()),
        n_pairs=int(len(iu[0])), n_pairs_both_tuned=int(pair_sig.sum()),
        pearson_r_noise_corr_vs_cos_pref_dir_difference=float(np.corrcoef(Cn[iu][pair_sig], dcos[pair_sig])[0, 1]),
        mean_noise_corr_pairs_within_45deg=float(Cn[iu][pair_sig & (dcos > np.cos(np.pi / 4))].mean()),
        mean_noise_corr_pairs_45_to_135deg=float(Cn[iu][pair_sig & (dcos <= np.cos(np.pi / 4)) & (dcos >= np.cos(3 * np.pi / 4))].mean()),
        mean_noise_corr_pairs_beyond_135deg=float(Cn[iu][pair_sig & (dcos < np.cos(3 * np.pi / 4))].mean()),
        reading="a dependence on preferred-direction similarity means the 'non-HD' residual is itself organised along the ring "
                "(represented angle deviating from tracked head angle, within-window movement, tracking error), not an unrelated signal")
    # independent-Poisson surrogate: same tuning (Poisson GLM on all wake windows), no shared non-HD variability
    lam = np.column_stack([fit_poisson_harm(theta, raw[:, u], int(Kp[u]))(theta) for u in range(U)])
    keys = ("ev_full", "ev_res", "ev_res_corr", "ev_res_corr_after_ring_removal", "r2_hd", "tangent_share_z", "gain_share_z", "tangent_share_n", "gain_share_n")
    lags = [1, 5, 25, 150]
    series = {"tangent_coefficient (represented-angle offset proxy)": lambda m: m["tan_coef"],
              "gain_coefficient": lambda m: m["gain_coef"],
              "normalised_residual_pc1": lambda m: m["pcn3"][:, 0], "normalised_residual_pc2": lambda m: m["pcn3"][:, 1],
              "normalised_residual_pc3": lambda m: m["pcn3"][:, 2]}
    ac_real = {k: lagged_autocorr(f(real), W["bin_index"], lags) for k, f in series.items()}
    ac_sur = {k: [] for k in series}
    sur = {k: [] for k in keys}
    for _ in range(n_surrogates):
        sm = hd_residual_summary(rng.poisson(lam).astype(float), theta, splits, K_u)
        for k in keys:
            sur[k].append(sm[k])
        for k, f in series.items():
            ac_sur[k].append(lagged_autocorr(f(sm), W["bin_index"], lags))
    sur = {k: np.array(v) for k, v in sur.items()}
    out["residual_temporal_structure"] = dict(
        lags_s=[lag * WIDTH for lag in lags],
        note="autocorrelation at exact lags; surrogate = independent Poisson noise around the same tuning (expected ~0)",
        autocorrelation_real=ac_real,
        autocorrelation_surrogate_mean={k: np.mean(v, 0) for k, v in ac_sur.items()},
        autocorrelation_surrogate_max_abs={k: np.abs(v).max(0) for k, v in ac_sur.items()},
        pearson_r_tangent_coefficient_vs_signed_ahv=float(np.corrcoef(real["tan_coef"], ahv)[0, 1]),
        pearson_r_tangent_coefficient_vs_abs_ahv=float(np.corrcoef(real["tan_coef"], np.abs(ahv))[0, 1]),
        pearson_r_gain_coefficient_vs_abs_ahv=float(np.corrcoef(real["gain_coef"], np.abs(ahv))[0, 1]),
        reading_of_ahv_correlations="a constant neural lead/lag would give tangent offset = lag * AHV, i.e. a clear correlation with signed AHV")
    out["ring_aligned_residual"] = dict(
        definition="share of residual variance lying along ONE unit direction per window: the ring tangent d(tuning)/d(theta) "
                   "(= a shift of the represented angle) or the multiplicative-gain direction; isotropic expectation is 1/n_units; "
                   "the surrogate gives the value expected from independent Poisson noise",
        isotropic_expectation=1.0 / U,
        z_units=dict(tangent_share_real=real["tangent_share_z"], tangent_share_surrogate_mean=float(sur["tangent_share_z"].mean()),
                     tangent_share_surrogate_max=float(sur["tangent_share_z"].max()),
                     gain_share_real=real["gain_share_z"], gain_share_surrogate_mean=float(sur["gain_share_z"].mean()),
                     gain_share_surrogate_max=float(sur["gain_share_z"].max())),
        normalised=dict(tangent_share_real=real["tangent_share_n"], tangent_share_surrogate_mean=float(sur["tangent_share_n"].mean()),
                        tangent_share_surrogate_max=float(sur["tangent_share_n"].max()),
                        gain_share_real=real["gain_share_n"], gain_share_surrogate_mean=float(sur["gain_share_n"].mean()),
                        gain_share_surrogate_max=float(sur["gain_share_n"].max())))
    excess = np.clip(real["ev_res"] - sur["ev_res"].mean(0), 0, None)
    exc_c = np.clip(real["ev_res_corr"] - sur["ev_res_corr"].mean(0), 0, None)
    exc_r = np.clip(real["ev_res_corr_after_ring_removal"] - sur["ev_res_corr_after_ring_removal"].mean(0), 0, None)
    out["independent_poisson_surrogate"] = dict(
        what="counts re-simulated as independent Poisson with each unit's fitted HD tuning (Poisson GLM, harmonic order chosen on val); "
             "identical pipeline; %d surrogates" % n_surrogates,
        hd_cv_r2_zscored_real=real["r2_hd"], hd_cv_r2_zscored_surrogate_mean=float(sur["r2_hd"].mean()), hd_cv_r2_zscored_surrogate_sd=float(sur["r2_hd"].std()),
        ratio_real_over_surrogate=float(real["r2_hd"] / sur["r2_hd"].mean()),
        full_pca_var_frac_top6_real=real["ev_full"][:6] / total,
        full_pca_var_frac_top6_surrogate_mean=(sur["ev_full"].mean(0) / sur["ev_full"].sum(1).mean())[:6],
        z_units_residual_eig_top6_real=real["ev_res"][:6], z_units_residual_eig_top6_surrogate_mean=sur["ev_res"].mean(0)[:6],
        z_units_residual_eig_top6_surrogate_max=sur["ev_res"].max(0)[:6],
        z_units_excess_residual_variance_fraction_of_total_private_plus_shared=float(excess.sum() / total),
        z_units_excess_in_top5_residual_pcs_fraction_of_total=float(excess[:5].sum() / total),
        residual_correlation_matrix=dict(
            why="each unit's residual rescaled to unit variance, so single-unit over-dispersion cancels and only SHARED structure can raise the top eigenvalues",
            eig_top8_real=real["ev_res_corr"][:8], eig_top8_surrogate_mean=sur["ev_res_corr"].mean(0)[:8], eig_top8_surrogate_max=sur["ev_res_corr"].max(0)[:8],
            n_real_eigs_above_largest_surrogate_eig=int((real["ev_res_corr"] > sur["ev_res_corr"][:, 0].max()).sum()),
            shared_fraction_of_normalised_residual_variance=float(exc_c.sum() / U), shared_fraction_in_top3=float(exc_c[:3].sum() / U),
            after_projecting_out_tangent_and_gain_direction=dict(
                eig_top8_real=real["ev_res_corr_after_ring_removal"][:8], eig_top8_surrogate_mean=sur["ev_res_corr_after_ring_removal"].mean(0)[:8],
                n_real_eigs_above_largest_surrogate_eig=int((real["ev_res_corr_after_ring_removal"] > sur["ev_res_corr_after_ring_removal"][:, 0].max()).sum()),
                shared_fraction_of_normalised_residual_variance=float(exc_r.sum() / U))),
        caveat="real spike counts are not exactly Poisson (bursting, refractoriness) and the surrogate has no within-window head movement; "
               "single-unit over-dispersion cannot create shared residual dimensions, so read the correlation-matrix eigenvalues for shared structure")
    return out


def check_F2(W, adn, other, splits, seed, n_null=20):
    """the non-ADn 'thalamus' units as a natural source of non-HD activity, and the mixed 49-unit population"""
    from sklearn.preprocessing import SplineTransformer
    rng = np.random.default_rng([seed, 62])
    theta, t = W["theta"], W["t"]
    out = dict(why="18 simultaneously recorded units are labelled 'thalamus' (not ADn). If they carry no HD tuning they are a ready-made, "
                   "real 'non-HD activity' population that can be mixed with the ADn units in controlled doses")
    zs = lambda C: (np.sqrt(C) - np.sqrt(C).mean(0)) / (np.sqrt(C).std(0) + 1e-12)  # noqa: E731
    raw_o = W["counts"][:, other]
    Zo = zs(raw_o)
    Uo = Zo.shape[1]
    pred = cv_predict_ols(theta, Zo, splits, np.full(Uo, 3))
    r2u = r2(Zo, pred)
    ev = np.sort(np.linalg.eigvalsh(np.corrcoef(Zo.T)))[::-1]
    min_shift = int(np.ceil(MIN_SHIFT_S / WIDTH))
    nul = np.array([np.sort(np.linalg.eigvalsh(np.corrcoef(zs(shuffle_units(raw_o, rng, min_shift)).T)))[::-1] for _ in range(n_null)])
    w, V = np.linalg.eigh(np.corrcoef(Zo.T))
    Po = Zo @ V[:, np.argsort(w)[::-1][:3]]
    ahv = np.where(np.isfinite(W["ahv"]), W["ahv"], 0.0)
    tn = (t - t[0]) / (t[-1] - t[0])
    Za = zs(W["counts"][:, adn])
    cov = {"ahv [ahv, |ahv|, ahv^2]": np.column_stack([ahv, np.abs(ahv), ahv ** 2]),
           "time_drift [cubic spline, 8 knots]": SplineTransformer(n_knots=8, degree=3, include_bias=False).fit_transform(tn[:, None]),
           "hd_harmonics_k1to3": harmonics(theta, 3)[:, 1:],
           "ADn_population [31 z-scored sqrt counts]": Za}
    out["non_adn_units"] = dict(
        n_units=Uo, hd_interleaved_cv_r2_per_unit_k1to3=r2u, hd_interleaved_cv_r2_pooled=float(1 - ((Zo - pred) ** 2).sum() / (Zo ** 2).sum()),
        hd_interleaved_cv_r2_max_unit=float(r2u.max()),
        corr_eig_top5_real=ev[:5], corr_eig_top5_unit_shift_null_mean=nul.mean(0)[:5], corr_eig_top5_unit_shift_null_max=nul.max(0)[:5],
        n_eigs_above_largest_null_eig=int((ev > nul[:, 0].max()).sum()),
        top_pc_var_frac=ev[:5] / Uo, participation_ratio=float(ev.sum() ** 2 / (ev ** 2).sum()),
        cv_r2_of_top3_pcs_by_covariate={k: cv_ridge_r2(X, Po, splits)[0] for k, X in cov.items()},
        null="each unit independently circularly shifted by >= 20 s, %d shuffles" % n_null)
    # mixed population
    Zall = zs(W["counts"])
    Uall = Zall.shape[1]
    w, V = np.linalg.eigh(np.corrcoef(Zall.T))
    o = np.argsort(w)[::-1]
    w, V = w[o], V[:, o]
    Pall = Zall @ V
    cv3 = r2(Pall, cv_predict_ols(theta, Pall, splits, np.full(Uall, 3)))
    rows = [dict(pc=i + 1, var_frac=float(w[i] / Uall), interleaved_cv_r2_hd_k1to3=float(cv3[i]),
                 frac_squared_loading_on_non_adn_units=float((V[other, i] ** 2).sum())) for i in range(10)]
    out["mixed_49_unit_population"] = dict(
        top10=rows, hd_share_of_total_variance_k1to3=float((w / Uall * cv3).sum()),
        variance_share_of_non_adn_units_by_construction=float(Uo / Uall),
        participation_ratio=float(w.sum() ** 2 / (w ** 2).sum()))
    return out


# --------------------------------------------------------------------------------------
# G / H: topology
# --------------------------------------------------------------------------------------
def maxmin(X, n, first):
    n = min(n, len(X))
    idx = np.empty(n, int)
    idx[0] = first
    dmin = np.linalg.norm(X - X[first], axis=1)
    for i in range(1, n):
        j = int(dmin.argmax())
        idx[i] = j
        dmin = np.minimum(dmin, np.linalg.norm(X - X[j], axis=1))
    return idx


def embed(raw, n_pcs, smooth_sigma=0.0):
    from sklearn.decomposition import PCA
    S = np.sqrt(raw)
    if smooth_sigma > 0:
        from scipy.ndimage import gaussian_filter1d
        S = gaussian_filter1d(S, smooth_sigma, axis=0, mode="nearest")
    Z = (S - S.mean(0)) / (S.std(0) + 1e-12)
    return PCA(n_components=n_pcs, svd_solver="full").fit_transform(Z)


def h1_summary(P, n_land, first, density_drop=0.0, k=20):
    from ripser import ripser
    keep = np.arange(len(P))
    if density_drop > 0:
        from sklearn.neighbors import NearestNeighbors
        dk = NearestNeighbors(n_neighbors=k + 1).fit(P).kneighbors(P)[0][:, -1]
        keep = np.where(dk <= np.quantile(dk, 1 - density_drop))[0]
    Q = P[keep]
    L = Q[maxmin(Q, n_land, first % len(Q))]
    dg = ripser(L, maxdim=1)["dgms"][1]
    life = dg[:, 1] - dg[:, 0]
    o = np.argsort(life)[::-1]
    scale = float(np.median(pdist(L)))
    top = life[o][:3]
    return dict(top3_h1_lifetimes=top, ratio_first_over_second=float(top[0] / top[1]) if len(top) > 1 and top[1] > 0 else None,
                top1_birth=float(dg[o[0], 0]), top1_death=float(dg[o[0], 1]), top1_death_over_birth=float(dg[o[0], 1] / dg[o[0], 0]),
                median_pairwise_landmark_distance=scale, top1_lifetime_over_median_distance=float(top[0] / scale),
                n_points=len(Q), n_landmarks=len(L))


def shuffle_units(raw, rng, min_shift):
    out = np.empty_like(raw)
    n = len(raw)
    for u in range(raw.shape[1]):
        out[:, u] = np.roll(raw[:, u], int(rng.integers(min_shift, n - min_shift)))
    return out


def ph_with_null(raw, n_pcs, n_land, n_null, rng, density_drop=0.0, smooth_sigma=0.0):
    first = int(rng.integers(0, len(raw)))
    real = h1_summary(embed(raw, n_pcs, smooth_sigma), n_land, first, density_drop)
    min_shift = int(np.ceil(MIN_SHIFT_S / WIDTH))
    nmax, nratio, nrel = [], [], []
    for _ in range(n_null):
        s = h1_summary(embed(shuffle_units(raw, rng, min_shift), n_pcs, smooth_sigma), n_land, first, density_drop)
        nmax.append(s["top3_h1_lifetimes"][0]); nratio.append(s["ratio_first_over_second"]); nrel.append(s["top1_lifetime_over_median_distance"])
    nmax, nratio, nrel = np.array(nmax), np.array(nratio, float), np.array(nrel)
    real["null"] = dict(
        n_shuffles=n_null, max_h1_lifetime=dict(mean=float(nmax.mean()), sd=float(nmax.std(ddof=1)), min=float(nmax.min()), max=float(nmax.max()), values=np.sort(nmax)),
        ratio_first_over_second=dict(mean=float(np.nanmean(nratio)), max=float(np.nanmax(nratio))),
        top1_lifetime_over_median_distance=dict(mean=float(nrel.mean()), max=float(nrel.max())),
        real_over_null_mean=float(real["top3_h1_lifetimes"][0] / nmax.mean()),
        real_z_vs_null=float((real["top3_h1_lifetimes"][0] - nmax.mean()) / nmax.std(ddof=1)),
        empirical_p=float((1 + (nmax >= real["top3_h1_lifetimes"][0]).sum()) / (1 + n_null)))
    real["settings"] = dict(n_pcs=n_pcs, n_landmarks=n_land, density_drop=density_drop, smooth_sigma_windows=smooth_sigma, first_landmark=first)
    return real


def circ_coord_report(phi, theta, tr, te, kept=None):
    """compare an unsupervised circular coordinate phi with measured head angle theta.
    A reflection (1 bit) and a rotation offset are fitted on the train block only."""
    def js_corr(a, b):
        sa, sb = np.sin(a - circ_mean(a)), np.sin(b - circ_mean(b))
        return float((sa * sb).sum() / np.sqrt((sa ** 2).sum() * (sb ** 2).sum()))

    best = None
    for sgn in (1, -1):
        off = circ_mean(theta[tr] - sgn * phi[tr])
        e_tr = abs_err_deg(theta[tr], sgn * phi[tr] + off).mean()
        if best is None or e_tr < best[2]:
            best = (sgn, off, e_tr)
    sgn, off, _ = best
    dec = (sgn * phi + off) % TWO_PI
    e_te = abs_err_deg(theta[te], dec[te])
    # monotone recalibration learned on the train block: decoded-angle bin -> circular mean of true angle (72 bins)
    nbk = 72
    bk = np.minimum((dec // (TWO_PI / nbk)).astype(int), nbk - 1)
    lut = np.array([circ_mean(theta[tr][bk[tr] == k]) if np.any(bk[tr] == k) else np.nan for k in range(nbk)])
    dec2 = np.where(np.isfinite(lut[bk]), lut[bk], dec)
    e_te2 = abs_err_deg(theta[te], dec2[te])
    # is the coordinate a monotone (degree +-1) but non-uniform reparametrisation of head angle?
    lf = lut[np.isfinite(lut)]
    dl = wrap(np.diff(np.r_[lf, lf[0]]))
    winding = float(dl.sum() / TWO_PI)
    h_phi = np.sort(np.bincount(bk, minlength=nbk))[::-1] / len(bk)
    h_th = np.sort(np.bincount(np.minimum((theta // (TWO_PI / nbk)).astype(int), nbk - 1), minlength=nbk))[::-1] / len(theta)
    rep = dict(
        lookup_winding_number=winding, lookup_frac_steps_in_winding_direction=float((np.sign(dl) == np.sign(winding)).mean()),
        lookup_n_empty_bins=int((~np.isfinite(lut)).sum()),
        mass_in_densest_10pct_of_circle_coordinate=float(h_phi[:nbk // 10].sum()), mass_in_densest_10pct_of_circle_head_angle=float(h_th[:nbk // 10].sum()),
        mass_in_densest_25pct_of_circle_coordinate=float(h_phi[:nbk // 4].sum()), mass_in_densest_25pct_of_circle_head_angle=float(h_th[:nbk // 4].sum()),
        jammalamadaka_sengupta_circular_corr_abs=abs(js_corr(theta, phi)), reflection_sign=int(sgn), offset_deg=float(np.rad2deg(off)),
        test_block_mean_abs_err_deg=float(e_te.mean()), test_block_median_abs_err_deg=float(np.median(e_te)),
        test_block_sector_balanced_mae_deg=sector_balanced_mae(e_te, theta[te])[0],
        frac_test_windows_err_gt_45deg=float((e_te > 45).mean()), frac_test_windows_err_gt_90deg=float((e_te > 90).mean()),
        after_train_block_recalibration_test_mean_abs_err_deg=float(e_te2.mean()),
        after_train_block_recalibration_test_median_abs_err_deg=float(np.median(e_te2)),
        after_train_block_recalibration_test_sector_balanced_mae_deg=sector_balanced_mae(e_te2, theta[te])[0])
    if kept is not None:
        m = kept[te]
        rep["test_block_kept_points_only_mean_abs_err_deg"] = float(e_te[m].mean())
        rep["test_block_kept_points_only_n"] = int(m.sum())
    return rep


def check_G(W, adn, tr, te, n_land, n_null, seed, use_dreimac=True):
    raw = W["counts"][:, adn]
    theta = W["theta"]
    nv = max(10, (n_null * 2) // 5)
    out = dict(method=dict(
        pipeline="ADn counts in valid wake windows -> sqrt -> z-score -> PCA -> maxmin landmarks (random first point, fixed seed) -> ripser maxdim=1 (Z/2)",
        null="each unit independently circularly shifted by >= 20 s (destroys population coordination, keeps single-unit statistics), whole pipeline recomputed",
        empirical_p="(1 + #null max lifetime >= real) / (1 + n_shuffles); its floor is 1 / (1 + n_shuffles)",
        variants_run="the five variants below were fixed before looking at any of them and all are reported; none was dropped",
        smoothing_note="the Gaussian-smoothing variant smooths along the sequence of valid windows, i.e. across the tracking gaps"))
    variants = [("base_6pcs", dict(n_pcs=6), n_null), ("pcs10", dict(n_pcs=10), nv),
                ("pcs6_density_filter_drop20pct_k20", dict(n_pcs=6, density_drop=0.2), nv),
                ("pcs6_gaussian_smooth_1window", dict(n_pcs=6, smooth_sigma=1.0), nv),
                ("pcs3", dict(n_pcs=3), nv)]
    for i, (name, kw, nn) in enumerate(variants):
        out[name] = ph_with_null(raw, n_land=n_land, n_null=nn, rng=np.random.default_rng([seed, 7, i]), **kw)
    # sensitivity of the real-data result to the first landmark (5 other starting points)
    P6 = embed(raw, 6)
    sens = {}
    for name, drop in (("base_6pcs", 0.0), ("pcs6_density_filter_drop20pct_k20", 0.2)):
        rr = [h1_summary(P6, n_land, int(f), drop) for f in np.random.default_rng([seed, 7, 99]).integers(0, len(P6), 5)]
        sens[name] = dict(top1_lifetime=[r["top3_h1_lifetimes"][0] for r in rr], ratio_first_over_second=[r["ratio_first_over_second"] for r in rr])
    out["landmark_start_sensitivity_real_data"] = sens
    if use_dreimac:
        cc_out = dict(
            input="PCA(6) of z-scored sqrt counts of all valid wake windows; %d landmarks (dreimac greedy permutation), prime 41, top H1 class" % n_land,
            supervision="none for the coordinate itself; reflection (1 bit) + rotation offset fitted on the train block, scored on the later test block; "
                        "the 'recalibration' rows additionally learn a 72-bin angle lookup on the train block",
            chance_mean_abs_err_deg=90.0, attempts=[])
        try:
            from dreimac import CircularCoords
            from sklearn.neighbors import NearestNeighbors

            def get(cc, label, standard_range):
                for perc in (0.5, 0.3, 0.7, 0.1, 0.9):
                    try:
                        phi = np.asarray(cc.get_coordinates(perc=perc, cocycle_idx=0, standard_range=standard_range)) % TWO_PI
                        cc_out["attempts"].append(dict(cloud=label, standard_range=standard_range, perc=perc, ok=True))
                        return phi, perc
                    except Exception as e:  # noqa: BLE001
                        cc_out["attempts"].append(dict(cloud=label, standard_range=standard_range, perc=perc, ok=False, error=repr(e)[:160]))
                return None, None

            def top3(cc):
                dg = cc.dgms_[1]
                life = np.sort(dg[:, 1] - dg[:, 0])[::-1]
                return life[:3], float(life[0] / life[1])

            # (1) full cloud
            cc_full = CircularCoords(P6, n_landmarks=n_land, prime=41)
            for sr in (True, False):
                phi, perc = get(cc_full, "full", sr)
                key = "full_cloud_standard_range" if sr else "full_cloud_nonstandard_range"
                if phi is None:
                    cc_out[key] = dict(failed="dreimac refused every perc value; see attempts")
                else:
                    rep = circ_coord_report(phi, theta, tr, te)
                    rep["perc"] = perc
                    rep["dreimac_top3_h1_lifetimes"], rep["dreimac_ratio_first_over_second"] = top3(cc_full)
                    cc_out[key] = rep
            # (2) density-filtered cloud (same filter as the PH variant); dropped windows get the
            #     circular mean of the coordinate of their 5 nearest kept neighbours in PCA space
            dk = NearestNeighbors(n_neighbors=21).fit(P6).kneighbors(P6)[0][:, -1]
            kept = dk <= np.quantile(dk, 0.8)
            cc_f = CircularCoords(P6[kept], n_landmarks=n_land, prime=41)
            phi_k, perc = get(cc_f, "density_filtered", True)
            sr_used = True
            if phi_k is None:
                phi_k, perc = get(cc_f, "density_filtered", False)
                sr_used = False
            if phi_k is None:
                cc_out["density_filtered_cloud"] = dict(failed="dreimac refused every perc value; see attempts")
            else:
                phi = np.empty(len(P6))
                phi[kept] = phi_k
                nb = NearestNeighbors(n_neighbors=5).fit(P6[kept]).kneighbors(P6[~kept])[1]
                phi[~kept] = np.arctan2(np.sin(phi_k[nb]).mean(1), np.cos(phi_k[nb]).mean(1)) % TWO_PI
                rep = circ_coord_report(phi, theta, tr, te, kept)
                rep["perc"], rep["standard_range"] = perc, sr_used
                rep["dreimac_top3_h1_lifetimes"], rep["dreimac_ratio_first_over_second"] = top3(cc_f)
                cc_out["density_filtered_cloud"] = rep
        except Exception as e:  # noqa: BLE001
            cc_out["failed"] = repr(e)
            cc_out["traceback"] = traceback.format_exc()[-800:]
        out["circular_coordinate_dreimac"] = cc_out
    return out


def sleep_counts(d, name, units):
    iv = d["intervals"][name]
    mats, n_per = [], []
    for a, b in zip(iv["start"], iv["stop"]):
        n = int(np.floor((b - a) / WIDTH + 1e-9))
        if n < 1:
            continue
        edges = a + WIDTH * np.arange(n + 1)
        mats.append(count_matrix([d["spikes"][u] for u in units], edges))
        n_per.append(n)
    return np.vstack(mats), n_per


def ring_model_stats(raw, rate_grid, grid, contiguous, min_spikes=5):
    """gain-invariant (multinomial) fit of the wake-fitted ring model to each population vector.
    ll_gain = max over angle of sum_u y_u log p_u(angle) minus the same under the state-mean
    unit shares, in nats per spike; also the smoothness of the decoded angle over time."""
    logp = np.log(rate_grid / rate_grid.sum(1, keepdims=True))
    ll = raw @ logp.T
    p0 = np.maximum(raw.sum(0) / raw.sum(), 1e-12)
    ll0 = raw @ np.log(p0)
    n = raw.sum(1)
    ok = n >= min_spikes
    hat = grid[ll.argmax(1)]
    pair = ok[1:] & ok[:-1] & contiguous[1:]
    step = abs_err_deg(hat[1:], hat[:-1])[pair]
    return dict(ll_gain_nats_per_spike=float((ll.max(1) - ll0)[ok].sum() / n[ok].sum()),
                median_decoded_step_deg=float(np.median(step)), frac_decoded_steps_lt_30deg=float((step < 30).mean()),
                frac_windows_ge_min_spikes=float(ok.mean()), n_step_pairs=int(pair.sum()))


def ring_model_with_null(raw, rate_grid, grid, contiguous, rng, n_null=10):
    real = ring_model_stats(raw, rate_grid, grid, contiguous)
    min_shift = int(np.ceil(MIN_SHIFT_S / WIDTH))
    nulls = [ring_model_stats(shuffle_units(raw, rng, min_shift), rate_grid, grid, contiguous) for _ in range(n_null)]
    out = dict(real=real, n_shuffles=n_null)
    for k in ("ll_gain_nats_per_spike", "median_decoded_step_deg", "frac_decoded_steps_lt_30deg"):
        v = np.array([x[k] for x in nulls])
        out["null_" + k] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), min=float(v.min()), max=float(v.max()))
    return out


def check_H(d, W, adn, Kp, tr, te, n_land, n_null, seed):
    out = {}
    ns = max(10, (n_null * 3) // 10)
    ep = d["intervals"]["epochs"]
    sleep_s = float(sum(b - a for a, b, tg in zip(ep["start"], ep["stop"], ep["tags"]) if "sleep" in tg))
    out["sleep_epochs_total_min"] = sleep_s / 60
    theta = W["theta"]
    raw_w = W["counts"][:, adn]
    grid = np.deg2rad(np.arange(1.5, 360, 3.0))
    out["wake_reference_population_rate_hz"] = float(raw_w.sum() / (len(raw_w) * WIDTH) / raw_w.shape[1])
    # wake reference for the ring-model statistics: tuning from the train block, scored on the test block
    try:
        cont = np.r_[False, np.diff(W["bin_index"][te]) == 1]
        out["ring_model_wake_test_block"] = ring_model_with_null(
            raw_w[te], poisson_tuning_grid(theta[tr], raw_w[tr], Kp, grid), grid, cont, np.random.default_rng([seed, 8, 50]))
        out["ring_model_wake_test_block"]["measured_head_angle_median_step_deg"] = float(
            np.median(abs_err_deg(theta[te][1:], theta[te][:-1])[cont[1:]]))
        grid_all = poisson_tuning_grid(theta, raw_w, Kp, grid)
    except Exception as e:  # noqa: BLE001
        out["ring_model_wake_test_block"] = dict(failed=repr(e))
        grid_all = None
    for i, name in enumerate(("rem", "sws")):
        if name not in d["intervals"]:
            out[name] = dict(available=False)
            continue
        iv = d["intervals"][name]
        dur = iv["stop"] - iv["start"]
        raw, n_per = sleep_counts(d, name, np.where(adn)[0])
        o = dict(available=True, n_intervals=len(dur), total_min=float(dur.sum() / 60), fraction_of_sleep_epochs=float(dur.sum() / sleep_s),
                 n_200ms_windows=int(sum(n_per)), n_intervals_ge_60s=int((dur >= 60).sum()),
                 mean_adn_population_rate_hz=float(raw.sum() / (len(raw) * WIDTH) / raw.shape[1]))
        try:
            o["persistent_homology_6pcs"] = ph_with_null(raw, n_pcs=6, n_land=n_land, n_null=ns, rng=np.random.default_rng([seed, 8, i]))
            o["persistent_homology_6pcs_density_filter_drop20pct_k20"] = ph_with_null(
                raw, n_pcs=6, n_land=n_land, n_null=ns, rng=np.random.default_rng([seed, 8, 10 + i]), density_drop=0.2)
        except Exception as e:  # noqa: BLE001
            o["persistent_homology_failed"] = repr(e)
        if grid_all is not None:
            try:
                cont = np.ones(len(raw), bool)
                cont[np.r_[0, np.cumsum(n_per)[:-1]]] = False
                o["ring_model_wake_tuning_applied_to_sleep"] = ring_model_with_null(raw, grid_all, grid, cont, np.random.default_rng([seed, 8, 20 + i]))
            except Exception as e:  # noqa: BLE001
                o["ring_model_wake_tuning_applied_to_sleep"] = dict(failed=repr(e))
        out[name] = o
    out["note"] = ("sleep windows have no head-angle label. Persistent homology: z-score and PCA refitted on each sleep state, intervals "
                   "concatenated, shuffle = each unit shifted by >= 20 s inside the concatenated series. Ring model: wake tuning curves "
                   "(Poisson GLM on all valid wake windows) applied to sleep population vectors with a gain-invariant multinomial likelihood "
                   "on a 3-degree grid; windows with < 5 ADn spikes are left out; decoded steps are taken only between adjacent windows of one interval")
    return out


# --------------------------------------------------------------------------------------
# I: decoding ceiling
# --------------------------------------------------------------------------------------
def poisson_tuning_grid(theta, raw, K_u, grid):
    return np.column_stack([fit_poisson_harm(theta, raw[:, u], int(K_u[u]))(grid) for u in range(raw.shape[1])])


def poisson_decode(raw, rate_grid, grid):
    ll = raw @ np.log(rate_grid).T - rate_grid.sum(1)[None, :]
    return grid[ll.argmax(1)]


def err_report(theta_true, theta_hat):
    e = abs_err_deg(theta_true, theta_hat)
    sb, per = sector_balanced_mae(e, theta_true)
    return dict(mean_abs_err_deg=float(e.mean()), median_abs_err_deg=float(np.median(e)), sector_balanced_mae_deg=sb,
                per_sector_mae_deg=per, frac_err_gt_45deg=float((e > 45).mean()))


def check_I(W, adn, Kp_adn, tr, va, te, seed):
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_poisson_deviance
    rng = np.random.default_rng([seed, 9])
    theta = W["theta"]
    grid = np.deg2rad(np.arange(0.5, 360, 1.0))
    raw = W["counts"][:, adn]
    out = dict(method=dict(
        bayes="independent-Poisson likelihood, flat prior, MAP on a 1-degree grid; tuning = Poisson GLM on harmonics (order per unit from check E, chosen on val)",
        metric="circular absolute error in degrees on the later-time test block; sector-balanced = mean of the twelve per-sector means",
        proposal_reference_deg=10.70))
    trva = np.r_[tr, va]
    out["bayes_poisson_adn_train_only"] = err_report(theta[te], poisson_decode(raw[te], poisson_tuning_grid(theta[tr], raw[tr], Kp_adn, grid), grid))
    out["bayes_poisson_adn_train_plus_val"] = err_report(theta[te], poisson_decode(raw[te], poisson_tuning_grid(theta[trva], raw[trva], Kp_adn, grid), grid))
    # all 49 units
    allraw = W["counts"]
    Ks = list(range(1, 9))
    Kall = np.array([Ks[int(np.argmin([mean_poisson_deviance(allraw[va, u], fit_poisson_harm(theta[tr], allraw[tr, u], K)(theta[va])) for K in Ks]))]
                     for u in range(allraw.shape[1])])
    out["bayes_poisson_all49_train_only"] = err_report(theta[te], poisson_decode(allraw[te], poisson_tuning_grid(theta[tr], allraw[tr], Kall, grid), grid))
    # 720-window designs of the first proposal
    sec_tr = sector_of(theta[tr])

    def sample(n_per_sector):
        ix = []
        for s in range(N_SECTORS):
            pool = tr[sec_tr == s]
            ix.append(rng.choice(pool, size=min(n_per_sector[s], len(pool)), replace=False))
        return np.concatenate(ix)

    bal = []
    for _ in range(5):
        ix = sample([60] * N_SECTORS)
        bal.append(err_report(theta[te], poisson_decode(raw[te], poisson_tuning_grid(theta[ix], raw[ix], Kp_adn, grid), grid)))
    out["bayes_poisson_adn_720_balanced"] = dict(
        n_subsamples=5, sector_balanced_mae_deg_mean=float(np.mean([b["sector_balanced_mae_deg"] for b in bal])),
        sector_balanced_mae_deg_sd=float(np.std([b["sector_balanced_mae_deg"] for b in bal], ddof=1)),
        mean_abs_err_deg_mean=float(np.mean([b["mean_abs_err_deg"] for b in bal])))
    imb_sb, imb_scarce, imb_rest = [], [], []
    sec_te = sector_of(theta[te])
    for s0 in range(N_SECTORS):
        scarce = [(s0 + j) % N_SECTORS for j in range(3)]
        ix = sample([6 if s in scarce else 78 for s in range(N_SECTORS)])
        hat = poisson_decode(raw[te], poisson_tuning_grid(theta[ix], raw[ix], Kp_adn, grid), grid)
        e = abs_err_deg(theta[te], hat)
        imb_sb.append(sector_balanced_mae(e, theta[te])[0])
        m = np.isin(sec_te, scarce)
        imb_scarce.append(float(e[m].mean())); imb_rest.append(float(e[~m].mean()))
    out["bayes_poisson_adn_720_imbalanced_13to1"] = dict(
        design="6 windows in each of three adjacent sectors, 78 in each other sector; one draw for each of the 12 positions of the scarce quadrant",
        sector_balanced_mae_deg_mean=float(np.mean(imb_sb)), sector_balanced_mae_deg_min=float(np.min(imb_sb)), sector_balanced_mae_deg_max=float(np.max(imb_sb)),
        scarce_quadrant_mae_deg_mean=float(np.mean(imb_scarce)), scarce_quadrant_mae_deg_max=float(np.max(imb_scarce)),
        other_sectors_mae_deg_mean=float(np.mean(imb_rest)), per_position_sector_balanced_mae_deg=imb_sb, per_position_scarce_quadrant_mae_deg=imb_scarce)
    # linear cos/sin ridge on z-scored sqrt counts
    for name, cols in (("adn", adn), ("all49", np.ones(W["counts"].shape[1], bool))):
        S = np.sqrt(W["counts"][:, cols])
        mu, sd = S[tr].mean(0), S[tr].std(0) + 1e-12
        Zs = (S - mu) / sd
        T = np.column_stack([np.cos(theta), np.sin(theta)])
        best = None
        for a in np.logspace(-2, 4, 13):
            m = Ridge(alpha=a).fit(Zs[tr], T[tr])
            p = m.predict(Zs[va])
            e = abs_err_deg(theta[va], np.arctan2(p[:, 1], p[:, 0])).mean()
            if best is None or e < best[0]:
                best = (e, a, m)
        p = best[2].predict(Zs[te])
        rep = err_report(theta[te], np.arctan2(p[:, 1], p[:, 0]))
        rep["ridge_alpha_selected_on_val"] = float(best[1]); rep["val_mean_abs_err_deg"] = float(best[0])
        out[f"linear_cos_sin_ridge_{name}"] = rep
    out["chance_mean_abs_err_deg"] = 90.0
    return out


# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nwb", required=True, help="path to Mouse32-140822.nwb")
    ap.add_argument("--out", required=True, help="path of the JSON file to write")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tuning-shuffles", type=int, default=2000)
    ap.add_argument("--ph-null", type=int, default=100,
                    help="shuffles for the base persistent-homology null (wake variants use 2/5 of it, sleep 3/10, min 10)")
    ap.add_argument("--landmarks", type=int, default=1000)
    ap.add_argument("--surrogates", type=int, default=20)
    ap.add_argument("--no-dreimac", action="store_true")
    args = ap.parse_args()

    np.random.seed(args.seed)
    t_start = time.time()
    res = dict(meta=dict(
        script="probe_hd_dataset.py", run_date="2026-12-06", status="EXPLORATORY - one animal, one session, one seed",
        nwb_file=Path(args.nwb).name, nwb_bytes=Path(args.nwb).stat().st_size, source_url="https://osf.io/jb2gd/download",
        seed=args.seed, args={k: v for k, v in vars(args).items() if k not in ("nwb", "out")},
        python=sys.version.split()[0], platform=platform.platform(), versions={}))
    for mod in ("numpy", "scipy", "sklearn", "h5py", "ripser", "dreimac"):
        try:
            res["meta"]["versions"][mod] = getattr(__import__(mod), "__version__", "unknown")
        except Exception as e:  # noqa: BLE001
            res["meta"]["versions"][mod] = "not importable: " + repr(e)

    d = load_nwb(args.nwb)
    w0, w1 = wake_interval(d)
    W = make_windows(d, w0, w1)
    adn = d["loc"] == "adn"
    other = ~adn
    timings, state = {}, {}

    def run(key, fn):
        t = time.time()
        try:
            r = fn()
            if isinstance(r, tuple):
                r, state[key] = r
            res[key] = r
        except Exception as e:  # noqa: BLE001
            res[key] = dict(failed=repr(e), traceback=traceback.format_exc()[-1500:])
        timings[key] = round(time.time() - t, 1)
        print(f"[{key}] {timings[key]} s" + ("  FAILED" if isinstance(res[key], dict) and "failed" in res[key] else ""), flush=True)

    run("A_inventory", lambda: check_A(d))
    run("B_reproduce", lambda: check_B(d, W))
    run("C_occupancy", lambda: check_C(W))
    run("D_tuning", lambda: check_D(d, args.tuning_shuffles, args.seed))
    run("E_hd_variance", lambda: check_E(W, adn, args.seed))
    if "E_hd_variance" in state and "D_tuning" in state:
        E = state["E_hd_variance"]
        run("F_non_hd", lambda: check_F(W, adn, other, E["K_u"], E["Kp"], E["splits"], state["D_tuning"], args.seed, args.surrogates))
        run("F2_non_adn_units", lambda: check_F2(W, adn, other, E["splits"], args.seed))
        run("G_topology", lambda: check_G(W, adn, E["tr"], E["te"], args.landmarks, args.ph_null, args.seed, not args.no_dreimac))
        run("I_decoding", lambda: check_I(W, adn, E["Kp"], E["tr"], E["va"], E["te"], args.seed))
        run("H_sleep", lambda: check_H(d, W, adn, E["Kp"], E["tr"], E["te"], args.landmarks, args.ph_null, args.seed))
    else:
        for k in ("F_non_hd", "F2_non_adn_units", "G_topology", "I_decoding", "H_sleep"):
            res[k] = dict(failed="skipped because check D or E failed")
    res["meta"]["seconds_per_check"] = timings
    res["meta"]["seconds_total"] = round(time.time() - t_start, 1)
    Path(args.out).write_text(json.dumps(jsonable(res), indent=1))
    print("wrote", args.out, "in", res["meta"]["seconds_total"], "s")


if __name__ == "__main__":
    main()
