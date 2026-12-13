"""Exploratory, post hoc curvature of held-out codes and neural tuning rings.

Added 2026-12-12 after seeing the registered results. Run H2 first. The
only encoder training here reproduces X1's natural asymmetric Poisson fits.
Head angle indexes the conditional mean of each held-out code after fitting.
"""

from collections import Counter, defaultdict
import csv
import json
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

if __package__:
    from . import common, h2_models_by_readouts as h2, x1_poisson_tuning_control as x1
else:
    import common
    import h2_models_by_readouts as h2
    import x1_poisson_tuning_control as x1

from tgml import audit
from tgml.curvature import _differentiate, fourier_curve_geometry
from tgml.decoders import harmonics
from tgml.metrics import circ_err_deg
from tgml.stats import sb_mae_from_errors
from tgml.surrogate import symmetrized_surrogate


STEM = "x2_curvature"
STATUS = "exploratory, post hoc (added 2026-12-12); total curvature in turns (circle = 1)"
N_GRID = 4320
ARC_ATOL = 1e-4
RECORDED_ATOL = 2e-3
SYMMETRIZED_ATOL = 2e-3
X1_ATOL_DEG = 1e-9
MAX_STEP_RAD = 1.0
TAU = 2 * np.pi
T = "total_abs_curvature"
Q = "isoperimetric_quotient"
PAIRS = (("hybrid", "grae"), ("sup", "grae"), ("grae", "ae"), ("surrogate_grae", "grae"))
NATURAL_PAIRS = (("poisson_grae", "grae"), ("surrogate_grae", "poisson_grae"))
PANELS = {"ae": "AE", "grae": "GRAE", "sup": "Supervised AE", "hybrid": "Hybrid",
          "poisson_grae": "GRAE, Poisson", "surrogate_grae": "GRAE, symmetrized"}


def _geometry(coefs, n_sectors):
    g = fourier_curve_geometry(coefs, n_sectors, N_GRID)
    if not g["max_step_rad"] < MAX_STEP_RAD:
        raise ValueError(f"Unresolved tangent step of {g['max_step_rad']:.6g} radians")
    return g


def _measure(code, theta, keep, order, n_sectors):
    """Fit a single (windows, 2) code and its scatter-matched circle on H2's sample."""
    z, t = code[keep], theta[keep]
    design = harmonics(t, order)
    coefs = np.linalg.lstsq(design, z, rcond=None)[0]
    g = _geometry(coefs, n_sectors)

    residual = z - design @ coefs
    tangent = design @ _differentiate(coefs)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    rt = (residual * tangent).sum(axis=1)
    rn = residual[:, 1] * tangent[:, 0] - residual[:, 0] * tangent[:, 1]
    radius = g["length"] / TAU
    phase = t + rt / radius
    reference = (radius + rn[:, None]) * np.column_stack([np.cos(phase), np.sin(phase)])
    null = _geometry(np.linalg.lstsq(design, reference, rcond=None)[0], n_sectors)

    row = {key: g[key] for key in ("length", "turning_number", T, Q, "curvature_cv",
                                    "max_step_rad", "min_speed_ratio")}
    row.update(turning_rounded=round(g["turning_number"]), arc_share=g["arc_share"].tolist(),
               sector_turning=g["sector_turning"].tolist(), null_total_abs_curvature=null[T],
               null_isoperimetric_quotient=null[Q],
               rms_residual_rel=float(np.sqrt(np.mean((residual**2).sum(axis=1))) / radius))
    return row, (z, coefs, g)


def _ordering_gap(theta, monotone, knn, n_sectors):
    """Compare readouts on the entire held-out fold, independently of curve order."""
    if monotone is None or knn is None:
        return None

    def error(pred):
        return sb_mae_from_errors(circ_err_deg(pred, theta), theta, n_sectors=n_sectors)

    return error(monotone) - error(knn)


def _neural_ring(ctx, data, counts):
    """Rebuild H2's sqrt-count coefficients before its midpoint integration."""
    k_max = ctx.cfg["decoders"]["tuning_harmonics_max"]
    with threadpool_limits(limits=1):
        orders = audit.hd_variance_share(counts, ctx.session.theta, data.train_idx,
                                         data.val_idx, k_max=k_max)["K"]
    design = audit._design(data.theta_train, k_max)
    y = np.sqrt(counts[data.train_idx], dtype=np.float64)
    coefs = np.zeros((design.shape[1], len(orders)))
    for k in np.unique(orders):
        cols = orders == k
        features = slice(0, 2 * k + 1)
        coefs[features, cols] = np.linalg.lstsq(design[:, features], y[:, cols], rcond=None)[0]
    g = _geometry(coefs, ctx.cfg["splits"]["n_sectors"])
    return dict(length=g["length"], total_abs_curvature=g[T], max_step_rad=g["max_step_rad"],
                arc_share=g["arc_share"].tolist())


def _held_out(ctx, archive, k):
    test = ctx.folds[k].test_idx
    theta = archive[f"f{k}_theta"]
    if not (np.array_equal(test, archive[f"f{k}_test_idx"])
            and np.array_equal(theta, ctx.session.theta[test])):
        raise ValueError(f"H2 test rows or angles differ in fold {k}")
    balanced = archive[f"f{k}_arc_test_idx"]
    keep = np.isin(test, balanced)
    if not keep.any() or keep.sum() != len(balanced):
        raise ValueError(f"Invalid H2 arc sample in fold {k}")
    return theta, keep


def _check_shares(rows, rings, stored):
    """Check every selected primary code and both F_s references, using derived seeds."""
    def key(r):
        return r["fold"], r["seed"], r["coverage"]

    index = {(*key(r), r["model"]): r for r in stored}
    neural = {pop: {key(r): r["arc_share"] for r in group} for pop, group in rings.items()}
    maxima = {}

    def compare(name, actual, reference, tolerance, fit):
        actual, reference = np.asarray(actual), np.asarray(reference)
        if actual.shape != reference.shape:
            raise ValueError(f"Invalid H5 sector count for {fit}")
        diff = np.abs(actual - reference)
        if not np.all(diff <= tolerance):
            raise ValueError(f"H5 {name} mismatch for {fit}, max deviation {diff.max()}")
        if name not in maxima or diff.max() > maxima[name][0]:
            maxima[name] = float(diff.max()), fit, int(diff.argmax())

    for row in rows:
        model = row["model"]
        if row["harmonics"] != h2.ARC_HARMONICS or model.startswith("poisson_"):
            continue
        fit = (*key(row), model)
        if fit not in index:
            raise ValueError(f"Missing H5 fisher_speed row for {fit}")
        source = index[fit]
        compare("m", row["arc_share"], source["m"], ARC_ATOL, fit)
        if model.startswith("surrogate_"):
            pop, tol = "symmetrized", SYMMETRIZED_ATOL
        else:
            pop, tol = "recorded", RECORDED_ATOL
        compare(pop, neural[pop][key(row)], source["F_s"], tol, fit)
    for name, (diff, fit, sector) in maxima.items():
        print(f"H5 {name} largest absolute deviation {diff:.9g} at {fit}, sector {sector}")


def _poisson_codes(ctx, data, raw, seed, records):
    """Retain the codes discarded by X1 and the readouts needed to check the refit."""
    counts = x1._surrogate_counts(raw, ctx.session.theta, ctx.folds[data.fold].train_idx, seed)
    fit_data = h2._surrogate_data(ctx, data, counts)
    start = len(ctx.fit_times)
    scores, codes, _ = h2._score_population(ctx, fit_data, seed, surrogate=True)
    for fit in ctx.fit_times[start:]:
        fit["population"] = "asymmetric_poisson"
    for arm in codes:
        for readout in x1.READOUTS:
            records.append(dict(fold=data.fold, seed=seed, model=arm, readout=readout,
                                pred=scores[arm].get(readout), theta=data.theta_test, t=data.t_test))
    return {"poisson_" + arm: (z, scores[arm].get("monotone"), scores[arm].get("knn"))
            for arm, z in codes.items()}


def _check_x1(ctx, records):
    """X1 saves pooled errors and marginal GRAE gaps, without per-fit scores."""
    path = ctx.out / f"{x1.STEM}.json"
    if not path.is_file():
        print("X1 unavailable for comparison")
        return
    source = json.loads(path.read_text(encoding="utf-8"))
    seeds = source["provenance"]["seeds"]
    if any(seeds.get(str(k)) != [common.seed_for(ctx, k, s) for s in ctx.seeds]
           for k in ctx.fold_ids):
        raise ValueError("X1 and X2 seeds differ")
    same_folds = len(seeds) == len(ctx.fold_ids)
    # X1 aggregates cannot be compared on a smaller set of fits.
    missing = {(r["model"], r["readout"]) for r in records if r["pred"] is None}
    if missing:
        print(f"X1 comparisons unavailable for missing predictions: {sorted(missing)}")
    errors = []
    for gap, lhs, rhs in (("G_O", "monotone", "knn"), ("G_M", "rigid", "monotone")):
        if ("grae", lhs) in missing or ("grae", rhs) in missing:
            continue
        expected = source["grae_gaps_deg"]["asymmetric_poisson"][gap]
        result = common.contrast_spread(records, ("grae", lhs), ("grae", rhs))
        for field in (("by_fold", "by_seed") if same_folds else ("by_fold",)):
            for index, value in result[field].items():
                errors.append(abs(value - expected[field][str(index)]))
    if same_folds:
        for arm in ("ae", "grae"):
            for name in x1.READOUTS:
                if (arm, name) in missing:
                    continue
                err, theta, _ = common.pooled_errors(records, arm, name)
                value = sb_mae_from_errors(err, theta, n_sectors=ctx.cfg["splits"]["n_sectors"])
                errors.append(abs(value - source["sb_mae_deg"][arm]["asymmetric_poisson"][name]))
    if not errors:
        print("No complete X1 comparisons available")
        return
    if not np.all(np.asarray(errors) <= X1_ATOL_DEG):
        raise ValueError(f"X1 asymmetric Poisson refit differs by up to {max(errors)} degrees")
    print(f"X1 refit matched {len(errors)} stored summaries, max error {max(errors):.9g} deg")


def _collect(ctx, archive, orders, figure):
    keys = defaultdict(dict)
    for key in archive.files:
        if key.endswith("_code"):
            fold, index, coverage, model = key.removesuffix("_code").split("_", maxsplit=3)
            keys[int(fold[1:]), int(index[1:]), coverage][model] = key

    raw = ctx.session.counts[:, ctx.session.unit_group == "adn"]
    n_sector = ctx.cfg["splits"]["n_sectors"]
    width = ctx.cfg["splits"]["imbalanced"]["scarce_width"]
    rows, panels, records = [], {}, []
    rings = {"recorded": [], "symmetrized": []}
    for k in ctx.fold_ids:
        fold = ctx.folds[k]
        theta, keep = _held_out(ctx, archive, k)
        for s in ctx.seeds:
            seed = common.seed_for(ctx, k, s)
            synthetic = symmetrized_surrogate(raw, ctx.session.theta, fold.train_idx, seed)
            for coverage in h2.COVERAGES:
                base = dict(fold=k, seed_index=s, seed=seed, coverage=coverage)
                data = common.prepare(ctx, fold, coverage, seed, s % (n_sector // width))
                if not np.array_equal(data.train_idx, archive[f"f{k}_s{s}_{coverage}_train_idx"]):
                    raise ValueError(f"H2 training rows differ for {base}")
                codes = {}
                for name, key in keys[k, s, coverage].items():
                    prefix = key.removesuffix("_code")
                    codes[name] = (archive[key], archive.get(prefix + "_monotone"),
                                   archive.get(prefix + "_knn"))
                if not codes:
                    raise ValueError(f"Missing H2 codes for {base}")
                if coverage == "natural":
                    codes.update(_poisson_codes(ctx, data, raw, seed, records))
                for model, (code, monotone, knn) in codes.items():
                    gap = _ordering_gap(theta, monotone, knn, n_sector)
                    for order in orders:
                        fit = dict(**base, model=model, harmonics=order)
                        try:
                            row, panel = _measure(code, theta, keep, order, n_sector)
                        except ValueError as error:
                            error.add_note(f"Failed code {fit}")
                            raise
                        rows.append(dict(**fit, **row, ordering_gap_deg=gap))
                        if model in PANELS and figure.items() <= fit.items():
                            panels[model] = panel
                for pop, counts in (("recorded", raw), ("symmetrized", synthetic)):
                    rings[pop].append(dict(**base, **_neural_ring(ctx, data, counts)))
            print(f"Measured fold {k}, seed {seed} across all coverages", flush=True)
    _check_x1(ctx, records)
    return rows, rings, panels


def _stats(values):
    if not values:
        return dict.fromkeys(("mean", "min", "max"))
    return dict(mean=float(np.mean(values)), min=min(values), max=max(values))


def _summarize(rows):
    """Summarize fit scalars only, without assuming independent replicates."""
    unit = [r for r in rows if abs(r["turning_rounded"]) == 1]
    other = [r for r in rows if abs(r["turning_rounded"]) != 1]

    def ordering(group):
        gaps = [r["ordering_gap_deg"] for r in group if r.get("ordering_gap_deg") is not None]
        return dict(n_fits=len(gaps), **_stats(gaps))

    counts = Counter(str(r["turning_rounded"]) for r in rows)
    null_t = _stats([r["null_" + T] for r in rows])
    null_q = _stats([r["null_" + Q] for r in rows])
    gap_q = [r["null_" + Q] - r[Q] for r in rows]
    gap_t = [r[T] - r["null_" + T] for r in rows]
    return dict(n_fits=len(rows), n_unit_turning=len(unit), turning_counts=dict(counts),
                total_abs_curvature=_stats([r[T] for r in rows]),
                isoperimetric_quotient=_stats([r[Q] for r in rows]),
                isoperimetric_quotient_unit_turning=_stats([r[Q] for r in unit]),
                rms_residual_rel=_stats([r["rms_residual_rel"] for r in rows]),
                ordering_gap_deg=dict(unit_turning=ordering(unit), other_turning=ordering(other)),
                noise_gap={Q: dict(min=min(gap_q), n_below=sum(x > 0 for x in gap_q)),
                           T: dict(min=min(gap_t), n_above=sum(x > 0 for x in gap_t))},
                noise_floor={T: {k: null_t[k] for k in ("mean", "max")},
                             Q: {k: null_q[k] for k in ("mean", "min")}})


def _paired(left, right):
    def by_fit(group):
        index = {(r["fold"], r["seed_index"]): r for r in group}
        if not index or len(index) != len(group):
            raise ValueError("Empty or duplicated fit in curvature comparison")
        return index

    a, b = by_fit(left), by_fit(right)
    if a.keys() != b.keys():
        raise ValueError("Unpaired curvature fits")

    def differences(field, keys):
        diff = [a[key][field] - b[key][field] for key in keys]
        return dict(**_stats(diff), n_positive=sum(x > 0 for x in diff) if diff else None)

    result = dict(n_fits=len(a))
    for field in (T, Q, "rms_residual_rel"):
        result[field] = differences(field, a)
    unit = [key for key in a if abs(a[key]["turning_rounded"]) == 1
            and abs(b[key]["turning_rounded"]) == 1]
    result[Q + "_unit_turning"] = dict(n_fits=len(unit), **differences(Q, unit))
    return result


def _summaries(rows, orders):
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[r["harmonics"], r["coverage"]][r["model"]].append(r)
    summary, paired = {}, {}
    for order in orders:
        key = f"K{order}"
        summary[key], paired[key] = {}, {}
        for coverage in h2.COVERAGES:
            models = groups[order, coverage]
            summary[key][coverage] = {name: _summarize(group) for name, group in models.items()}
            pairs = PAIRS + NATURAL_PAIRS if coverage == "natural" else PAIRS
            paired[key][coverage] = {f"{a}_minus_{b}": _paired(models[a], models[b])
                                     for a, b in pairs}
    return summary, paired


def _neural_summary(ctx, rings):
    n_units = int(np.count_nonzero(ctx.session.unit_group == "adn"))
    neural = dict(space=f"square-root counts, ADn units; in {n_units}-D any non-planar ring "
                        "has T > 1, so T is not a count of dents",
                  n_units=n_units, harmonics_max=ctx.cfg["decoders"]["tuning_harmonics_max"])
    for pop, rows in rings.items():
        summary = {}
        for coverage in h2.COVERAGES:
            turns = [r[T] for r in rows if r["coverage"] == coverage]
            summary[coverage] = dict(n_fits=len(turns), total_abs_curvature=_stats(turns))
        neural[pop] = dict(rows=rows, summary=summary)
    return neural


def _save_csv(path, rows):
    def flatten(row):
        record = dict(row)
        for name in ("arc_share", "sector_turning"):
            for i, value in enumerate(record.pop(name, [])):
                record[f"{name}_{i}"] = value
        return dict(**record, status=STATUS)

    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flatten(rows[0])))
        writer.writeheader()
        writer.writerows(map(flatten, rows))


def _figure(ctx, panels, figure):
    """Show one natural-coverage fit at the primary order, oriented by signed area."""
    fig = plt.figure(figsize=(7.2, 3.45))
    top = fig.subplots(1, len(PANELS), gridspec_kw=dict(
        left=0.045, right=0.993, bottom=0.566, top=0.845, wspace=0.1))
    bottom = fig.subplots(1, len(PANELS), sharey=True, gridspec_kw=dict(
        left=0.045, right=0.993, bottom=0.18, top=0.426, wspace=0.1))
    cmap = LinearSegmentedColormap.from_list("signed", [
        (0, "#843c08"), (0.375, "#df8a21"), (0.5, "#fff8e5"),
        (0.625, "#3594ba"), (1, "#123667")])
    for name, ax, bar in zip(PANELS, top, bottom, strict=True):
        z, coefs, g = panels[name]
        orientation = -1 if g["signed_area"] < 0 else 1
        curve = harmonics(g["theta_grid"], figure["harmonics"]) @ coefs
        segments = np.stack((curve, np.roll(curve, -1, axis=0)), axis=1)
        color = g["curvature"] * (g["length"] / TAU) * orientation
        ax.scatter(*z.T, s=1.7, color="#cbd0d4", linewidths=0, rasterized=True)
        line = LineCollection(segments, array=color, cmap=cmap, clim=(-4, 4),
                              linewidths=1.55, capstyle="round", rasterized=True)
        ax.add_collection(line)
        ax.autoscale_view()
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_axis_off()
        ax.set_title(f"{PANELS[name]}\nQ = {g[Q]:.2f}, T = {g[T]:.2f}", fontsize=7.2, pad=2)

        n = len(g["arc_share"])
        width = 360 / n
        centers = (np.arange(n) + 0.5) * width
        bars = bar.bar(centers, g["sector_turning"] * orientation * n, width=0.84 * width,
                       color="#68accd", label="Turning per sector (circle = 1)")
        bar.axhline(1, color="#48515b", linestyle="--", linewidth=0.65)
        arcs, = bar.plot(centers, g["arc_share"] * n, "o-", ms=2.1, lw=1, color="#b94b06",
                         label="Arc length per sector (circle = 1)")
        bar.set(xlim=(0, 360), xticks=centers[::n // 3])
        bar.tick_params(labelsize=6.5, pad=1.5, length=2, width=0.5)
        bar.spines[["top", "right"]].set_visible(False)
        bar.spines[["left", "bottom"]].set_linewidth(0.5)

    cax = fig.add_axes([0.515, 0.509, 0.31, 0.023])
    scale = fig.colorbar(line, cax=cax, orientation="horizontal", ticks=[-4, -2, 0, 2, 4])
    scale.ax.tick_params(labelsize=6.5, length=2, pad=1.5)
    scale.outline.set_linewidth(0.4)
    fig.text(0.49, 0.52, "Normalized curvature (circle = 1)", ha="right", va="center", fontsize=7.5)
    fig.text(0.5, 0.968, f"Exploratory, post hoc (added 2026-12-12)   •   Natural coverage, "
             f"fold {figure['fold']}, seed index {figure['seed_index']}, K = {figure['harmonics']}",
             ha="center", fontsize=8)
    fig.text(0.5, 0.079, "Head direction (deg)", ha="center", fontsize=7.5)
    fig.legend(handles=[bars, arcs], ncol=2, frameon=False, loc="lower center", fontsize=7.5)
    common.savefig(fig, ctx, STEM)
    plt.close(fig)


def main() -> None:
    """Save descriptive, post hoc fit summaries, sector vectors and the H2 example."""
    start = perf_counter()
    ctx = common.setup(common.parse_args(__doc__))
    orders = dict(primary=h2.ARC_HARMONICS)
    sensitivity = ctx.cfg["readouts"]["rigid_harmonics"]
    if sensitivity != h2.ARC_HARMONICS:
        orders["sensitivity"] = sensitivity
    table = json.loads((ctx.out / "h2_table2.json").read_text(encoding="utf-8"))
    figure = dict(fold=table["figure_fold"], seed_index=table["figure_seed_index"],
                  coverage="natural", harmonics=h2.ARC_HARMONICS)
    h5 = json.loads((ctx.out / "h5_symmetry.json").read_text(encoding="utf-8"))
    with np.load(ctx.out / "h2_predictions.npz", allow_pickle=False) as archive:
        rows, rings, panels = _collect(ctx, archive, orders.values(), figure)
    _check_shares(rows, rings, h5["fisher_speed"]["sectors"])
    summary, paired = _summaries(rows, orders.values())
    neural = _neural_summary(ctx, rings)
    if figure["fold"] in ctx.fold_ids:
        _figure(ctx, panels, figure)
    else:
        print("H2 example fold outside --folds, skipping figure")
        figure = None
    _save_csv(ctx.out / f"{STEM}.csv", rows)
    _save_csv(ctx.out / f"{STEM}_neural.csv",
              [dict(population=pop, **r) for pop, group in rings.items() for r in group])
    elapsed = perf_counter() - start
    folds = "1 fold" if len(ctx.fold_ids) == 1 else f"{len(ctx.fold_ids)} folds"
    seeds = "1 seed" if len(ctx.seeds) == 1 else f"{len(ctx.seeds)} seeds"
    common.save_json(ctx, STEM, dict(
        status=STATUS,
        curve="Fourier conditional mean of the code given head angle on held-out windows; "
              "scatter around it is not measured and smooths it",
        fits=f"{folds} x {seeds} sharing test windows within a fold; "
             "descriptive mean, min and max, no interval",
        harmonics=orders, n_grid=N_GRID, rows=rows, summary=summary, paired=paired,
        neural_ring=neural, figure=figure, elapsed_s=elapsed))
    print(f"{STATUS}. {len(rows)} code rows, {sum(map(len, rings.values()))} neural rows, "
          f"{elapsed:.2f} s.")


if __name__ == "__main__":
    main()
