"""H4 nuisance titration and the paired C4 contrast on held-out wake windows."""

from collections import defaultdict
from dataclasses import dataclass, replace
import fcntl
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

if __package__ in (None, ""):
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

import h5py
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from experiments import common
from tgml.config import project_root
from tgml.data import load_wake_grid
from tgml.metrics import sector_balanced_mae
from tgml.models import encode
from tgml.readouts import make_ladder
from tgml.splits import Fold, make_folds
from tgml.stats import holm, paired_block_bootstrap, sb_mae_from_errors
from tgml.topology import loop_stats


ARMS = ("grae", "sup", "hybrid")
PD_FILE = Path("feasibility_probe/probe_results.json")


def _nested_subsets(directions, sizes, seed):
    """Select nested, evenly spaced ranks on a seeded circular order of units."""
    order = np.argsort(directions, kind="stable")
    order = np.roll(order, np.random.default_rng(seed).integers(len(order)))
    selected = np.zeros(len(order), dtype=bool)
    subsets = {}
    for k in sorted(sizes):
        if not selected.sum() < k <= len(order):
            raise ValueError("decoy sizes must be distinct positive ADn subset sizes")
        remaining = np.flatnonzero(~selected)
        n_add = k - int(selected.sum())
        ranks = np.rint(np.arange(n_add) * len(remaining) / n_add).astype(int)
        selected[remaining[ranks]] = True
        # Keep column identity/order identical between the two full-dose controls.
        subsets[k] = np.sort(order[selected])
    return subsets


def _source_bins(edges, lags):
    """Return (all wake bins, lags) source bins for a block-local backward shift."""
    source = np.empty((edges[-1], len(lags)), dtype=np.intp)
    for left, right in zip(edges[:-1], edges[1:]):
        local = np.arange(right - left)[:, None]
        source[left:right] = left + (local - lags) % (right - left)
    return source


def _clock_inputs(ctx, units):
    """Align tracked targets with complete spike bins and their guarded CV folds."""
    session = ctx.session
    width = ctx.cfg["data"]["bin_s"]
    path = project_root() / ctx.cfg["data"]["nwb_path"]
    counts, starts = load_wake_grid(str(path), width)
    bins = np.searchsorted(starts, session.t)
    if (bins >= len(starts)).any() or not np.array_equal(starts[bins], session.t):
        raise ValueError("tracked window starts differ from the complete wake grid")
    angles = np.full(len(starts), np.nan)
    angles[bins] = session.theta
    splits = ctx.cfg["splits"]
    grid_folds = make_folds(starts, splits["n_blocks"], splits["guard_s"],
                            session.wake_start, session.wake_stop)
    edges = np.cumsum([0] + [len(f.test_idx) for f in grid_folds])
    for fold, left, right in zip(ctx.folds, edges[:-1], edges[1:]):
        if not np.array_equal(np.flatnonzero((bins >= left) & (bins < right)), fold.test_idx):
            raise ValueError("shift blocks differ from CV test blocks")
    clock = np.append(starts, session.wake_start + len(starts) * width)
    return bins, counts[:, units], angles, edges, clock, grid_folds


def _training_directions(ctx, units, clock, eligible_bins, n_angles):
    """Fit the probe's occupancy-corrected tuning curves on eligible frames and spikes."""
    # searchsorted returns 0 and len(clock) outside the half-open wake bins.
    allowed = np.zeros(len(clock) + 1, dtype=bool)
    allowed[eligible_bins + 1] = True

    def eligible(times):
        return allowed[np.searchsorted(clock, times, side="right")]

    with h5py.File(project_root() / ctx.cfg["data"]["nwb_path"], "r") as f:
        track = f["acquisition/CompassDirection/ry"]
        t = track["timestamps"][:]
        frame_dt = np.median(np.diff(t))
        keep = eligible(t)
        # Frame timestamps determine nearest neighbours even across mask boundaries.
        # Only eligible frames contribute angles or occupancy to a tuning curve.
        theta = track["data"][:][keep].astype(float) % (2 * np.pi)
        sectors = np.full(len(t), -1, dtype=int)
        sectors[keep] = np.minimum(theta // (2 * np.pi / n_angles), n_angles - 1).astype(int)
        occupancy = np.bincount(sectors[keep], minlength=n_angles) * frame_dt
        if (occupancy == 0).any():
            raise ValueError("empty preferred-direction angle bin in eligible training frames")

        rates = np.empty((n_angles, len(units)))
        ends = np.r_[0, f["units/spike_times_index"][:]]
        for j, unit in enumerate(units):
            spikes = f["units/spike_times"][ends[unit]:ends[unit + 1]]
            spikes = spikes[eligible(spikes)]
            right = t.searchsorted(spikes)
            left = (right - 1).clip(0, len(t) - 1)
            right = right.clip(0, len(t) - 1)
            near = np.where(np.abs(spikes - t[left]) <= np.abs(t[right] - spikes), left, right)
            valid = keep[near] & (np.abs(spikes - t[near]) <= frame_dt / 2)
            rates[:, j] = np.bincount(sectors[near[valid]], minlength=n_angles) / occupancy
    centers = (np.arange(n_angles) + 0.5) * (2 * np.pi / n_angles)
    return np.angle((rates * np.exp(1j * centers[:, None])).sum(axis=0)) % (2 * np.pi)


@dataclass
class _DosePlan:
    fold: Fold
    columns: dict[str, np.ndarray]
    source_ok: np.ndarray


def _dose_columns(n_adn, n_other, subsets):
    """Index one jointly preprocessed matrix: original, untuned, decoy, scrambled."""
    base = np.arange(n_adn)
    decoy_start = n_adn + n_other
    columns = {"baseline": base, "untuned": np.arange(decoy_start)}
    columns.update({f"decoy_{k}": np.r_[base, decoy_start + idx] for k, idx in subsets.items()})
    columns["scrambled"] = np.r_[base, decoy_start + n_adn + base]
    return columns


def _lag_correlation(theta, theta_lag, threshold):
    """Correlate the four cos/sin pairs on rows with an observed lagged angle."""
    valid = np.isfinite(theta_lag)
    now, then = theta[valid], theta_lag[valid]
    corr = np.corrcoef([np.cos(now), np.sin(now), np.cos(then), np.sin(then)])[:2, 2:]
    maximum = float(np.abs(corr).max())
    return dict(cos_cos=corr[0, 0], cos_sin=corr[0, 1], sin_cos=corr[1, 0],
                sin_sin=corr[1, 1], max_abs=maximum, n_observed_lag_pairs=len(now),
                threshold=threshold, passed=maximum < threshold)


def _interventions(ctx):
    session = ctx.session
    cfg = ctx.cfg
    units = np.flatnonzero(session.unit_group == "adn")
    metadata = json.loads((project_root() / PD_FILE).read_text())["D_tuning"]
    pd_by_unit = {r["unit"]: r["pref_dir_deg"] for r in metadata["units"] if r["location"] == "adn"}
    if set(pd_by_unit) != set(units):
        raise ValueError("frozen preferred-direction metadata differs from the NWB ADn units")
    directions = np.deg2rad([pd_by_unit[u] for u in units])
    seed = cfg["seeds"]["base"]
    sizes = cfg["nuisance"]["decoy_k"]
    reference = _nested_subsets(directions, sizes, seed)
    if len(units) not in sizes:
        raise ValueError("C4 requires an all-ADn decoy dose")

    bins, spikes, angles, edges, clock, grid_folds = _clock_inputs(ctx, units)
    width = cfg["data"]["bin_s"]
    lag_s = cfg["nuisance"]["decoy_lag_s"]
    lag = round(lag_s / width)
    if not np.isclose(lag * width, lag_s) or lag < 1:
        raise ValueError("decoy lag must be a positive whole number of bins")
    max_lag = int(np.diff(edges).min()) - lag
    if max_lag < lag:
        raise ValueError("CV blocks are too short for scrambled lags")
    lags = np.random.default_rng(seed).integers(lag, max_lag + 1, size=len(units))
    sources = _source_bins(edges, np.r_[lag, lags])[bins]
    theta_lag = angles[sources[:, 0]]
    other = session.counts[:, session.unit_group == "other"]
    extra = np.column_stack((other, spikes[sources[:, 0]],
                             spikes[sources[:, 1:], np.arange(len(units))]))

    # The full and smoke dose lists use the same decoy and all scrambled lags.
    # Check every fold before limiting model fits to the requested folds.
    eligible_counts, restricted, source_ok = {}, {}, {}
    for fold, grid_fold in zip(ctx.folds, grid_folds, strict=True):
        # Only the target needs tracking. Source spikes need a guarded training bin.
        training_bin = np.zeros(len(spikes), dtype=bool)
        training_bin[grid_fold.train_idx] = True
        good = np.column_stack((training_bin[sources[:, 0]], training_bin[sources[:, 1:]].all(axis=1)))
        rows = fold.train_idx[good[fold.train_idx].all(axis=1)]
        eligible_counts[fold.k] = len(rows)
        if fold.k in ctx.fold_ids:
            restricted[fold.k] = replace(fold, train_idx=rows)
            source_ok[fold.k] = good
    required = cfg["splits"]["n_train"]
    print("H4 eligible training windows by fold:", eligible_counts, flush=True)
    infeasible = {k: count for k, count in eligible_counts.items() if count < required}
    if infeasible:
        raise ValueError(f"H4 needs {required} distinct windows per fit; eligible counts "
                         f"in infeasible folds: {infeasible}")

    plans, by_fold = {}, {}
    threshold = cfg["nuisance"]["max_lag_corr"]
    session_wide = _lag_correlation(session.theta, theta_lag, threshold)
    fold_corr = {}
    n_angles = metadata["method"]["n_angle_bins"]
    for k, fold in restricted.items():
        test = fold.test_idx
        fold_corr[k] = dict(test=_lag_correlation(session.theta[test], theta_lag[test], threshold),
                            sampled_train_by_seed={})
        pd = _training_directions(ctx, units, clock, bins[fold.train_idx], n_angles)
        subsets = _nested_subsets(pd, sizes, seed)
        plans[k] = _DosePlan(fold, _dose_columns(len(units), other.shape[1], subsets), source_ok[k])
        by_fold[k] = dict(
            subset_unit_ids={n: units[idx].tolist() for n, idx in subsets.items()},
            n_replaced_vs_all_data={n: len(np.setdiff1d(idx, reference[n])) for n, idx in subsets.items()},
            source_violations_by_seed={},
        )

    info = dict(
        pd_source="Eligible training windows, with spikes assigned to the nearest tracking frame "
                  "within half a frame and rates normalized by angular occupancy.",
        pd_n_angle_bins=n_angles, subset_seed=seed, by_fold=by_fold,
        all_data_reference=str(PD_FILE),
        all_data_subset_unit_ids={n: units[idx].tolist() for n, idx in reference.items()},
        eligible_count_by_fold=eligible_counts,
        scrambled_unit_ids=units.tolist(), scrambled_lags_s=(lags * width).tolist(),
        lag_s=lag_s, block_edges_bins=edges.tolist(), n_clock_bins=len(spikes),
        n_tracking_windows=len(bins), n_observed_lag_pairs=session_wide["n_observed_lag_pairs"],
        lag_corr=dict(session_wide=session_wide, by_fold=fold_corr),
    )
    return extra, theta_lag, plans, info


def _fit_dose(ctx, name, data, seed, theta_lag, prefix, archive):
    real, delayed, fit_rows = [], [], []
    fold = data.fold
    mask = np.ones(len(data.train_idx), bool)
    first = len(ctx.fit_times)
    fits = common.fit_arms(ctx, data, list(ARMS), mask, seed)
    for entry in ctx.fit_times[first:]:
        entry["operation"] = name

    lag_train, lag_test = theta_lag[data.train_idx], theta_lag[data.test_idx]
    train_ok, test_ok = np.isfinite(lag_train), np.isfinite(lag_test)
    for arm, tr in fits.items():
        train, test = encode(tr, data.X_train), encode(tr, data.X_test)
        scores = common.score_code(ctx, train, test, data.theta_train, mask, ["knn"])
        pred = scores["knn"]
        # Compare the two clocks on exactly the same calibration and test rows.
        knn = make_ladder(ctx.cfg)["knn"]
        calibration, evaluation = train[train_ok], test[test_ok]
        knn.fit(train, calibration, data.theta_train[train_ok])
        paired_real = knn.predict(evaluation)
        knn.fit(train, calibration, lag_train[train_ok])
        decoy_pred = knn.predict(evaluation)
        real_error = sector_balanced_mae(paired_real, data.theta_test[test_ok])
        decoy_error = sector_balanced_mae(decoy_pred, lag_test[test_ok])
        fit_rows.append(dict(
            operation=name, model=arm, fold=fold, seed=seed, train_count=len(mask),
            decoy_train_count=int(train_ok.sum()), decoy_test_count=int(test_ok.sum()),
            real_mae_deg=sector_balanced_mae(pred, data.theta_test),
            matched_real_mae_deg=real_error, decoy_mae_deg=decoy_error,
            follows_decoy=bool(decoy_error < real_error), seconds=tr.seconds,
            radial_cv=float(scores["_radial_cv"]),
        ))
        common_keys = dict(model=arm, readout="knn", fold=fold, seed=seed)
        real.append(dict(**common_keys, pred=pred, theta=data.theta_test, t=data.t_test))
        delayed.append(dict(**common_keys, pred=decoy_pred, theta=lag_test[test_ok],
                            t=data.t_test[test_ok]))
        key = f"{prefix}_{name}_{arm}"
        archive[f"{key}_knn"] = pred
        archive[f"{key}_decoy_knn"] = decoy_pred
        archive[f"{key}_matched_real_knn"] = paired_real
    return real, delayed, fit_rows


def _collect(ctx, extra, theta_lag, plans, info, archive):
    real, delayed, fits = defaultdict(list), defaultdict(list), defaultdict(list)
    for fold in ctx.fold_ids:
        plan = plans[fold]
        for s in ctx.seeds:
            seed = common.seed_for(ctx, fold, s)
            # Preprocessing is column-wise. One draw and transform supplies every dose.
            shared = common.prepare(ctx, plan.fold, "natural", seed, extra_counts=extra)
            bad_decoy, bad_scrambled = (~plan.source_ok[shared.train_idx]).sum(axis=0)
            if bad_decoy or bad_scrambled:
                raise ValueError(f"shifted sources outside training period in fold {fold}, seed {seed}")
            info["by_fold"][fold]["source_violations_by_seed"][seed] = dict(
                decoy=int(bad_decoy), scrambled=int(bad_scrambled))
            train_corr = info["lag_corr"]["by_fold"][fold]["sampled_train_by_seed"]
            train_corr[seed] = _lag_correlation(shared.theta_train, theta_lag[shared.train_idx],
                                                ctx.cfg["nuisance"]["max_lag_corr"])
            prefix = f"f{fold}_s{seed}"
            archive[f"{prefix}_train_idx"] = shared.train_idx
            archive[f"f{fold}_t"] = shared.t_test
            archive[f"f{fold}_test_idx"] = shared.test_idx
            archive[f"f{fold}_theta"] = shared.theta_test
            archive[f"f{fold}_theta_lag"] = theta_lag[shared.test_idx]
            for name, columns in plan.columns.items():
                data = replace(shared, X_train=shared.X_train.take(columns, axis=1),
                               X_val=shared.X_val.take(columns, axis=1),
                               X_test=shared.X_test.take(columns, axis=1))
                r, d, f = _fit_dose(ctx, name, data, seed, theta_lag, prefix, archive)
                real[name].extend(r)
                delayed[name].extend(d)
                fits[name].extend(f)
    return real, delayed, fits


def _interval(a, b, theta, t, options):
    result = paired_block_bootstrap(a, b, theta, t, **options)
    return {key: val for key, val in result.items() if key != "boot"}


def _benefit(store):
    return common.paired_pooled(store, ("grae", "knn"), ("hybrid", "knn"))


def _c4(decoy, scrambled, options):
    store = [dict(r, model=f"{dose}_{r['model']}")
             for dose, records in (("decoy", decoy), ("scrambled", scrambled))
             for r in records]
    # Validate the four conditions against one anchor, including fold and seed
    # identity. Chronological pooling alone can conceal a swap of whole folds.
    anchor = ("decoy_grae", "knn")
    g, h, theta, t = common.paired_pooled(store, anchor, ("decoy_hybrid", "knn"))
    _, gs, _, _ = common.paired_pooled(store, anchor, ("scrambled_grae", "knn"))
    _, hs, _, _ = common.paired_pooled(store, anchor, ("scrambled_hybrid", "knn"))
    return _interval(g - h, gs - hs, theta, t, options)


def _c4_spread(decoy, scrambled, margin):
    """Subtract the two B estimates within each fold and within each seed rank."""
    spread = {}
    for key in ("by_fold", "by_seed"):
        a, b = decoy[key], scrambled[key]
        if a.keys() != b.keys():
            raise ValueError(f"C4 has unmatched {key} estimates")
        spread[key] = {i: value - b[i] for i, value in a.items()}
    by_fold = spread["by_fold"].values()
    lo, hi = min(by_fold), max(by_fold)
    return dict(**spread, fold_range=[lo, hi], margins=[margin], unstable=lo < margin < hi)


def _figure(ctx, rows, diagrams):
    fig = Figure(figsize=(11, 3.5), layout="constrained")
    axes = fig.subplots(1, 4, gridspec_kw={"width_ratios": [2.0, 1, 1, 1]})
    ax = axes[0]
    decoys = [r for r in rows if r["operation"] == "baseline" or r["operation"].startswith("decoy")]
    ax.plot([r["rho"] for r in decoys], [r["B_deg"] for r in decoys], color="0.7", zorder=0)
    styles = {"baseline": ("#444444", "o"), "untuned": ("#009E73", "s"),
              "scrambled": ("#D55E00", "D")}
    markers = ("^", "v", "P", "X", "<", ">")
    for i, row in enumerate(r for r in rows if r["operation"].startswith("decoy_")):
        styles[row["operation"]] = ("#0072B2", markers[i % len(markers)])
    for row in rows:
        color, marker = styles[row["operation"]]
        x = row["rho"]
        ax.vlines(x, row["B_lo_deg"], row["B_hi_deg"], color=color, lw=2)
        ax.plot(x, row["B_deg"], color=color, marker=marker, linestyle="none",
                label=row["operation"].replace("_", " ").capitalize())
    ax.axhline(0, color="0.6", lw=.8)
    ax.axhline(ctx.cfg["stats"]["margin_deg"], color="0.45", lw=1, ls="--")
    ax.set(xlabel="Added / original variance (ρ)", ylabel="GRAE − hybrid kNN error (°)",
           title="Supervised benefit")
    ax.legend(frameon=False, fontsize=8, ncols=2)
    nonempty = [d for d in diagrams.values() if d.size]
    upper = max((float(d.max()) for d in nonempty), default=1.) * 1.06
    for i, ((name, dgm), panel) in enumerate(zip(diagrams.items(), axes[1:])):
        panel.plot([0, upper], [0, upper], lw=.8, color="0.6")
        panel.scatter(dgm[:, 0], dgm[:, 1], color="#0072B2", s=9, alpha=.75, linewidths=0)
        title = name.replace("_", " ").capitalize()
        if name == f"decoy_{min(ctx.cfg['nuisance']['decoy_k'])}":
            title += f" (fold {min(ctx.fold_ids)})"
        panel.set(title=title, xlabel="Birth (a.u.)",
                  xlim=(0, upper), ylim=(0, upper), aspect="equal")
        if i == 0:
            panel.set_ylabel("H₁ death (a.u.)")
    common.savefig(fig, ctx, "fig4_titration")


def _atomic_json(path, payload):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        json.dump(payload, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
    Path(tmp.name).replace(path)


def _merge_c4(out, p):
    # Use the same directory lock as the other contrast writers.
    directory = os.open(out, os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        path = out / "contrasts.json"
        raw = json.loads(path.read_text()) if path.exists() else {}
        raw["C4"] = p
        _atomic_json(path, raw)
        family = ["C1", "C2", "C3", "C4"]
        if all(k in raw for k in family):
            _atomic_json(out / "contrasts_holm.json",
                         dict(zip(family, holm([raw[k] for k in family]))))
    finally:
        os.close(directory)


def main() -> None:
    """Fit H4, save per-window predictions (radians), dose summaries and Fig. 4."""
    start = perf_counter()
    ctx = common.setup(common.parse_args(__doc__))
    extra, theta_lag, plans, info = _interventions(ctx)
    cfg = ctx.cfg
    stats = cfg["stats"]
    seed = cfg["seeds"]["base"]
    options = dict(block_s=stats["block_s"], n_boot=stats["n_boot"], seed=seed,
                   margin=stats["margin_deg"], ci=stats["ci"])
    adn = ctx.session.counts[:, ctx.session.unit_group == "adn"]
    n_adn = adn.shape[1]
    sqrt_counts = np.sqrt(np.column_stack((adn, extra)), dtype=float)
    unit_var = sqrt_counts.var(axis=0)
    original_var = unit_var[:n_adn].sum()
    sizes = cfg["nuisance"]["decoy_k"]
    ph_doses = {"baseline", f"decoy_{min(sizes)}", f"decoy_{n_adn}"}
    archive, diagrams, topology, spreads = {}, {}, {}, {}
    rows, fits = [], []
    real_by_dose, delayed_by_dose, fits_by_dose = _collect(ctx, extra, theta_lag, plans, info, archive)
    diagram_fold = min(ctx.fold_ids)
    for name, columns in plans[diagram_fold].columns.items():
        k = len(columns) - n_adn
        rho_by_fold = {f: unit_var[p.columns[name][n_adn:]].sum() / original_var
                       for f, p in plans.items()}
        rho = np.mean(list(rho_by_fold.values()))
        real, delayed, fit_rows = real_by_dose[name], delayed_by_dose[name], fits_by_dose[name]
        fits.extend(fit_rows)
        benefit = _interval(*_benefit(real), options)
        spread = common.contrast_spread(real, ("grae", "knn"), ("hybrid", "knn"),
                                        margins=(stats["margin_deg"],))
        spreads[name] = spread
        row = dict(operation=name, k=k, rho=rho, B_deg=benefit["diff"],
                   B_lo_deg=benefit["lo"], B_hi_deg=benefit["hi"],
                   B_fold_min_deg=spread["fold_range"][0], B_fold_max_deg=spread["fold_range"][1],
                   B_spread=spread, rho_by_fold=rho_by_fold)
        for arm in ARMS:
            err, theta, _ = common.pooled_errors(delayed, arm, "knn")
            row[f"{arm}_decoy_mae_deg"] = sb_mae_from_errors(err, theta)
            row[f"{arm}_share_following"] = np.mean(
                [f["follows_decoy"] for f in fit_rows if f["model"] == arm])
        row["share_following"] = np.mean([f["follows_decoy"] for f in fit_rows])
        rows.append(row)
        if name in ph_doses:
            cloud = sqrt_counts.take(columns, axis=1)
            # This descriptive whole-population diagram never enters a model fit.
            ph = loop_stats(cloud - cloud.mean(axis=0), seed, cfg, density_filter=True)
            diagrams[name] = ph["dgm1"]
            topology[name] = dict(dgm1=ph["dgm1"].tolist(), n_filtered=ph["n_points"],
                                  n_input_units=cloud.shape[1], density_filter=True,
                                  subset_fold=diagram_fold)

    decoy_name = f"decoy_{adn.shape[1]}"
    c4 = _c4(real_by_dose[decoy_name], real_by_dose["scrambled"], options)
    c4["spread"] = _c4_spread(spreads[decoy_name], spreads["scrambled"], stats["margin_deg"])
    table = pd.DataFrame(rows).drop(columns=["B_spread", "rho_by_fold"])
    for end, value in zip(("min", "max"), c4["spread"]["fold_range"]):
        table.loc[table["operation"] == decoy_name, f"C4_fold_{end}_deg"] = value
    common.save_table(ctx, "h4_titration", table)
    common.save_predictions(ctx, "h4_predictions", **archive)
    _figure(ctx, rows, diagrams)
    seconds = perf_counter() - start
    common.save_json(ctx, "h4_titration", dict(
        doses=rows, fits=fits, nuisance=info, topology=topology, C4=c4,
        rho_summary="Mean across selected folds of whole-session added/original variance.",
        C4_direction="B(all-unit decoy) minus B(scrambled), degrees",
        following_rule="Decoy MAE < real MAE, both calibrated and scored on the same observed lag pairs.",
        elapsed_s=seconds))
    _merge_c4(ctx.out, c4["p_above_margin"])
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    corr = info["lag_corr"]
    print(f"{info['lag_s']:g} s lag, session_wide max |r| "
          f"{corr['session_wide']['max_abs']:.4f} (threshold {cfg['nuisance']['max_lag_corr']:g})")
    for fold, values in corr["by_fold"].items():
        sampled = ", ".join(f"{s}: {r['max_abs']:.4f}"
                            for s, r in values["sampled_train_by_seed"].items())
        print(f"Fold {fold} lag max |r|, sampled training by seed {{{sampled}}}, "
              f"test {values['test']['max_abs']:.4f}")
    print(f"C4 {c4['diff']:.3f}° [{c4['lo']:.3f}, {c4['hi']:.3f}], "
          f"raw p {c4['p_above_margin']:.4g}")
    print(f"{len(fits)} model fits, mean {np.mean([f['seconds'] for f in fits]):.3f} s/fit, "
          f"total {seconds:.2f} s")


if __name__ == "__main__":
    main()
