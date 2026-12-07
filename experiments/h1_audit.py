"""Table 1. Population topology on wake and tuning estimates on held-out blocks."""

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments import common
from tgml import audit, topology
from tgml.config import load_config, project_root
from tgml.data import load_session, load_wake_grid
from tgml.decoders import BayesDecoder
from tgml.metrics import sector_balanced_mae
from tgml.readouts import winding_report
from tgml.splits import make_folds, sample_training
from tgml.stats import block_ids


@contextmanager
def _timed(timings, step, **details):
    start = perf_counter()
    try:
        yield
    finally:
        timings.append(dict(step=step, seconds=perf_counter() - start, **details))


def _fev_interval(y, errors_by_seed, t, block_s, n_boot, ci, seed):
    """Pool (seed, test window) squared-error totals before resampling blocks."""
    blocks = block_ids(t, block_s)
    n = np.bincount(blocks)
    y = np.asarray(y, dtype=float)
    # Block sums retain the cross-block term in the resampled variance.
    sums = np.zeros((len(n), y.shape[1]))
    squares = np.zeros_like(sums)
    errors_by_seed = np.asarray(errors_by_seed)
    errors = np.bincount(blocks, weights=errors_by_seed.mean(axis=0))
    np.add.at(sums, blocks, y)
    np.add.at(squares, blocks, y * y)

    def estimate(weights, error_totals):
        size = (weights @ n)[:, None]
        total = weights @ sums
        # Count moments are integral, so a constant unit has exactly zero scatter.
        scatter = (weights @ squares) * size - total**2
        floor_counts = np.where(scatter > 0, total, 0)
        denominator = (scatter - size * floor_counts).sum(axis=1) / size[:, 0]**2
        residual = (error_totals - floor_counts.sum(axis=1)) / size[:, 0]
        ratio = np.divide(residual, denominator, where=denominator > 0,
                          out=np.full_like(residual, np.nan))
        value = 1 - ratio
        return denominator, np.where(value <= 1, value, np.nan), value > 1

    all_blocks = np.ones((1, len(n)), dtype=int)
    den, point, high = estimate(all_blocks, all_blocks @ errors)
    _, seed_shares, seed_above_one = estimate(all_blocks, errors_by_seed.sum(axis=1))
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(n), size=(n_boot, len(n)))
    weights = np.zeros_like(draws)
    np.add.at(weights, (np.arange(n_boot)[:, None], draws), 1)
    denominators, shares, above_one = estimate(weights, weights @ errors)
    valid = shares[np.isfinite(shares)]
    tail = (1 - ci) / 2
    lo, hi = (np.quantile(valid, [tail, 1 - tail])
              if len(valid) and np.isfinite(point[0]) else (np.nan, np.nan))
    summary = dict(supra_poisson_share_frac=float(point[0]),
                   supra_poisson_denominator=float(den[0]),
                   denominator_nonpositive=bool(den[0] <= 0),
                   share_above_one=bool(high[0]), supra_poisson_ci_low_frac=float(lo),
                   supra_poisson_ci_high_frac=float(hi), bootstrap_blocks=len(n),
                   bootstrap_denominator_nonpositive=int((denominators <= 0).sum()),
                   bootstrap_above_one=int(above_one.sum()), bootstrap_valid=len(valid))
    return summary, seed_shares, seed_above_one


def _sqrt_scores(design, counts, train, chunks, test):
    y = np.sqrt(counts, dtype=np.float64)
    pred, _ = audit._tuning_predictions(design, y, train, chunks, test, poisson=False)
    mse = ((y[test] - pred) ** 2).mean(axis=0)
    varying = np.ptp(counts[test], axis=0) > 0
    var = y[test].var(axis=0)[varying]
    if not varying.any():
        return np.nan, np.nan
    return 1 - mse.sum() / var.sum(), (1 - mse[varying] / var).mean()


def _null_comparison(real, null):
    """Include ties and the observed statistic in the Monte Carlo tail."""
    maximum = float(np.max(null))
    if np.isnan(real) or np.isnan(maximum):
        return maximum, np.nan
    return maximum, (1 + np.count_nonzero(null >= real)) / (1 + len(null))


def _population(counts, grid, valid, cfg, timings, width):
    seed = cfg["seeds"]["base"]
    # PCA re-centers before either topology pipeline, making subtraction
    # of any training sqrt-count mean an exact translation of the same cloud.
    if cfg["preprocess"]["mode"] != "sqrt_center":
        raise ValueError("the H1 population audit requires sqrt_center")
    x = np.sqrt(counts, dtype=np.float64)
    summary = dict(wake_grid_windows=len(grid), tracking_valid_windows=len(x))
    for filtered, name in ((True, "filtered"), (False, "unfiltered")):
        with _timed(timings, f"loop_{name}", bin_s=width):
            observed = topology.loop_stats(x, seed, cfg, filtered)
        with _timed(timings, f"null_{name}", bin_s=width):
            null = topology.unit_shift_null(grid, seed, cfg["topology"]["n_shuffles"],
                                            cfg, filtered, valid=valid)["ratio"]
        if filtered:
            summary["density_retained"] = observed["n_points"]
        ratio = observed["ratio"]
        maximum, p = _null_comparison(ratio, null)
        summary.update({f"loop_ratio_{name}": ratio, f"null_max_{name}": maximum,
                        f"p_{name}": p, f"null_undefined_{name}": int(np.isnan(null).sum())})
    coords = np.full(len(x), np.nan)
    with _timed(timings, "dreimac", bin_s=width):
        try:
            report = topology.circular_coordinate_report(x, seed, cfg)
        except ValueError as exc:
            if str(exc) != "no persistent H1 class for a circular coordinate":
                raise
            summary["coordinate_status"] = str(exc)
        else:
            coords[report["kept"]] = report["coord"]
            summary.update(coordinate_status="ok", coordinate_uncovered=report["n_uncovered"],
                           cover_radius=report["cover_radius"])
    return summary, coords


def _count_fit(ctx, counts, design, train, test, seed, timings, details):
    theta, opts = ctx.session.theta, ctx.cfg["decoders"]
    train, chunks = audit._training_chunks(train, len(theta))
    # The public variance-share API only returns a scalar. Keep the same
    # Fourier fits and their window-level predictions for the paired bootstrap.
    with _timed(timings, "variance_tuning", **details):
        rates, _ = audit._tuning_predictions(design, counts, train, chunks,
                                             np.arange(len(theta)), poisson=True)
        squared_error = (counts[test] - rates[test]) ** 2
        pooled, equal = _sqrt_scores(design, counts, train, chunks, test)
    with _timed(timings, "poisson_surrogate", **details):
        surrogate = np.random.default_rng(seed).poisson(rates)
        _, surrogate_equal = _sqrt_scores(design, surrogate, train, chunks, test)
    with _timed(timings, "bayesian_decoder", **details):
        bayes = BayesDecoder(opts["tuning_harmonics_max"], opts["poisson_alpha"],
                             opts["n_angle_bins"]).fit(counts[train], theta[train])
        err = sector_balanced_mae(bayes.predict(counts[test]), theta[test],
                                  ctx.cfg["splits"]["n_sectors"])
    return squared_error.sum(axis=1), dict(sqrt_total_share_frac=pooled, equal_weight_r2=equal,
                                           poisson_surrogate_equal_weight_r2=surrogate_equal,
                                           bayesian_mae_deg=err)


def _coordinate_fit(ctx, coords, fold, seed):
    theta = ctx.session.theta
    covered = np.isfinite(coords)
    train_pool = fold.train_idx[covered[fold.train_idx]]
    test = fold.test_idx[covered[fold.test_idx]]
    n = ctx.cfg["splits"]["n_train"]
    scores = dict(dreimac_rigid_mae_deg=np.nan, dreimac_monotone_mae_deg=np.nan,
                  dreimac_radial_cv=np.nan)
    coverage = dict(coordinate_train_pool=len(train_pool), coordinate_n_test=len(test),
                    coordinate_n_train=0, winding_number=np.nan, winding_ambiguous=None)
    if not len(test):
        return scores, dict(coverage, readout_status="no covered test windows")
    z_test = np.column_stack((np.cos(coords[test]), np.sin(coords[test])))
    winding = winding_report(z_test, theta[test])
    coverage.update(winding_number=winding["winding"], winding_ambiguous=winding["ambiguous"])
    if len(train_pool) < n:
        return scores, dict(coverage, readout_status="insufficient covered training windows")
    train = sample_training(train_pool, theta, "natural", n, seed, cfg=ctx.cfg)
    z_train = np.column_stack((np.cos(coords[train]), np.sin(coords[train])))
    predictions = common.score_code(ctx, z_train, z_test, theta[train], np.ones(n, bool),
                                    ["rigid", "monotone"])
    for name in ("rigid", "monotone"):
        scores[f"dreimac_{name}_mae_deg"] = sector_balanced_mae(
            predictions[name], theta[test], ctx.cfg["splits"]["n_sectors"])
    scores["dreimac_radial_cv"] = predictions["_radial_cv"]
    return scores, dict(coverage, coordinate_n_train=n, readout_status="ok")


def _fold_row(ctx, counts, coords, design, fold, timings):
    test = fold.test_idx
    errors, fits = [], []
    width = ctx.cfg["data"]["bin_s"]
    n_train = ctx.cfg["splits"]["n_train"]
    for s in ctx.seeds:
        seed = common.seed_for(ctx, fold.k, s)
        details = dict(bin_s=width, fold=fold.k, seed=seed)
        train = sample_training(fold.train_idx, ctx.session.theta, "natural", n_train,
                                seed, cfg=ctx.cfg)
        # The small per-unit GLMs otherwise start a thread team for each fit.
        with threadpool_limits(limits=1):
            err, scores = _count_fit(ctx, counts, design, train, test, seed, timings, details)
        with _timed(timings, "coordinate_readouts", **details):
            readouts, coverage = _coordinate_fit(ctx, coords, fold, seed)
        errors.append(err)
        fits.append(dict(seed=seed, **scores, **readouts))
    # The sector average is linear in each seed's absolute errors since all
    # seeds score the same test windows (also for the fixed filtered cloud).
    row = {key: np.mean([fit[key] for fit in fits]) for key in fits[0] if key != "seed"}
    stats = ctx.cfg["stats"]
    with _timed(timings, "block_bootstrap", bin_s=width, fold=fold.k):
        interval, shares, above_one = _fev_interval(
            counts[test], errors, ctx.session.t[test], stats["block_s"], stats["n_boot"],
            stats["ci"], common.seed_for(ctx, fold.k, 0))
    for fit, share, high in zip(fits, shares, above_one, strict=True):
        fit.update(supra_poisson_share_frac=share, share_above_one=bool(high),
                   denominator_nonpositive=interval["denominator_nonpositive"])
    spread = {}
    for key in ("supra_poisson_share_frac", *row):
        values = [fit[key] for fit in fits]
        spread[f"seed_min_{key}"] = np.min(values)
        spread[f"seed_max_{key}"] = np.max(values)
    return dict(bin_s=width, fold=fold.k, n_train=n_train, n_test=len(test),
                **interval, **row, **spread, **coverage), fits


def _width_context(ctx, width):
    if width == ctx.cfg["data"]["bin_s"]:
        return ctx
    data = dict(ctx.cfg["data"], bin_s=width)
    cfg = dict(ctx.cfg, data=data)
    session = load_session(str(project_root() / data["nwb_path"]), bin_s=width,
                           min_samples=data["min_tracking_samples"])
    folds = make_folds(session.t, cfg["splits"]["n_blocks"], cfg["splits"]["guard_s"],
                       session.wake_start, session.wake_stop)
    return replace(ctx, cfg=cfg, session=session, folds=folds)


def _table_column(row):
    def score(key):
        def fmt(value):
            if np.isnan(value):
                return "--"
            if key == "dreimac_radial_cv":
                return f"{value:.2e}"
            return f"{100 * value:.1f}" if key.endswith("_frac") else f"{value:.3f}"

        point = fmt(row[key])
        if f"seed_min_{key}" in row:
            low, high = row[f"seed_min_{key}"], row[f"seed_max_{key}"]
            if np.isnan(low) or np.isnan(high):
                return f"{point} [undefined]"
            return f"{point} [{fmt(low)}--{fmt(high)}]"
        return point

    winding = "--" if row["winding_ambiguous"] else score("winding_number")
    return {
        "Tuning and Bayesian, full test block (train / test)": f"{row['n_train']} / {row['n_test']}",
        "Supra-Poisson share (%)": score("supra_poisson_share_frac"),
        "Pooled variance above floor": score("supra_poisson_denominator"),
        "95% CI, lower (%)": score("supra_poisson_ci_low_frac"),
        "95% CI, upper (%)": score("supra_poisson_ci_high_frac"),
        "Sqrt-count share (%)": score("sqrt_total_share_frac"),
        "Equal-weight R²": score("equal_weight_r2"),
        "Surrogate R²": score("poisson_surrogate_equal_weight_r2"),
        "Bayesian MAE (deg)": score("bayesian_mae_deg"),
        "Wake grid / tracking-valid windows":
            f"{row['wake_grid_windows']} / {row['tracking_valid_windows']}",
        "Density-filtered windows": str(row["density_retained"]),
        "Filtered loop ratio": score("loop_ratio_filtered"),
        "Filtered null maximum": score("null_max_filtered"),
        "Filtered p": score("p_filtered"),
        "Unfiltered loop ratio": score("loop_ratio_unfiltered"),
        "Unfiltered null maximum": score("null_max_unfiltered"),
        "Unfiltered p": score("p_unfiltered"),
        "DREiMac, density-filtered (train / test)":
            f"{row['coordinate_n_train']} / {row['coordinate_n_test']}",
        "Winding number (test only)": winding,
        "Rigid MAE (deg)": score("dreimac_rigid_mae_deg"),
        "Monotone MAE (deg)": score("dreimac_monotone_mae_deg"),
        "Radial CV": score("dreimac_radial_cv"),
    }


def _write_table(ctx, rows):
    frame = pd.DataFrame(rows)
    frame.to_csv(ctx.out / "h1_table1.csv", index=False, na_rep="NaN")
    tables = []
    for width, group in frame.groupby("bin_s", sort=False):
        panel = pd.DataFrame({f"Fold {r['fold']}": _table_column(r)
                              for r in group.to_dict("records")})
        panel.columns.name = f"{width:g} s, estimate [seed min--max]"
        tables.append(panel.to_latex(escape=True).replace("R²", "$R^2$"))
    (ctx.out / "h1_table1.tex").write_text("\n\n".join(tables), encoding="utf-8")


def main() -> None:
    """Write fold-level audit estimates and run provenance for each bin width."""
    timings, rows, seed_rows = [], [], []
    with _timed(timings, "setup"):
        ctx = common.setup(common.parse_args(__doc__))
    cfg = ctx.cfg
    if cfg["decoders"]["poisson_alpha"] != load_config()["decoders"]["poisson_alpha"]:
        raise ValueError("tgml.audit fits with the registered Poisson penalty")
    for width in cfg["audit"]["bin_widths_s"]:
        with _timed(timings, "windowing", bin_s=width):
            current = _width_context(ctx, width)
            session = current.session
            grid, starts = load_wake_grid(str(project_root() / cfg["data"]["nwb_path"]), width)
            indices = np.rint((session.t - session.wake_start) / width).astype(np.intp)
            valid = np.zeros(len(starts), dtype=bool)
            valid[indices] = True
            if (not np.array_equal(starts[valid], session.t)
                    or not np.array_equal(grid[valid], session.counts)):
                raise ValueError("wake grid does not match the session times and counts")
        adn = session.unit_group == "adn"
        counts = session.counts[:, adn]
        population, coords = _population(counts, grid[:, adn], valid, current.cfg, timings, width)
        design = audit._design(session.theta, cfg["decoders"]["tuning_harmonics_max"])
        for k in current.fold_ids:
            row, fits = _fold_row(current, counts, coords, design, current.folds[k], timings)
            rows.append(dict(row, **population))
            seed_rows.extend(dict(bin_s=width, fold=k, **fit) for fit in fits)
    _write_table(ctx, rows)
    # Standard JSON uses null for undefined numbers. Preserve an infinite
    # single-loop ratio distinctly from an undefined empty diagram.
    def records(values):
        return [{k: (None if np.isnan(v) else "Infinity" if np.isposinf(v) else v)
                 if isinstance(v, (float, np.floating)) else v for k, v in row.items()}
                for row in values]

    common.save_json(ctx, "h1_table1", dict(
        rows=records(rows), per_seed=records(seed_rows), timings=timings,
        n_shuffles=cfg["topology"]["n_shuffles"], n_landmarks=cfg["topology"]["n_landmarks"],
        topology_seed=cfg["seeds"]["base"], n_boot=cfg["stats"]["n_boot"],
        ci=cfg["stats"]["ci"], block_s=cfg["stats"]["block_s"],
        bootstrap_seed_rule="first registered seed of each fold",
        interval="Percentiles of valid block draws when the observed share is defined.",
        window_samples={
            "tuning_and_bayesian": "Variance shares, confidence limits, R² and Bayesian MAE "
                                   "use n_train natural training windows and n_test windows "
                                   "from the full test block.",
            "topology": "Independent unit shifts use wake_grid_windows. Observed and null "
                        "clouds use tracking_valid_windows before density filtering. "
                        "density_retained is the number of observed filtered windows.",
            "dreimac": "Rigid and monotone MAE and radial CV use coordinate_n_train and "
                       "coordinate_n_test covered density-filtered windows. Winding uses "
                       "coordinate_n_test only.",
        },
        coordinate_scope="Transductive wake cloud. Calibration uses a natural sample of "
                         "covered training windows. Winding and errors use covered test windows."))
    print(f"Wrote {len(rows)} Table 1 row(s) to {ctx.out}")


if __name__ == "__main__":
    main()
