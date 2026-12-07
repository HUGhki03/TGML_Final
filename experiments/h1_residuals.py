"""Table 1b. In-sample and held-out ADn residuals and the tuning-curve ring."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from scipy.spatial.distance import cdist
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments import common
from experiments.h1_audit import _width_context
from tgml import audit
from tgml.config import load_config
from tgml.metrics import sector_balanced_mae
from tgml.readouts import winding_report


def _fit_curve(theta, sqrt_counts, orders):
    """Fit a Fourier curve to (training windows, units) square-root counts."""
    basis = audit._design(theta, orders.max())
    coef = np.zeros((basis.shape[1], len(orders)))
    for k in np.unique(orders):
        terms, units = slice(0, 2 * k + 1), orders == k
        coef[terms, units] = np.linalg.lstsq(basis[:, terms], sqrt_counts[:, units],
                                             rcond=None)[0]
    return coef


def _derivative_coefficients(coef):
    """Differentiate the fitted cosine/sine series with respect to radians."""
    k = np.arange(1, (len(coef) + 1) // 2)[:, None]
    derivative = np.zeros_like(coef)
    derivative[1::2] = k * coef[2::2]
    derivative[2::2] = -k * coef[1::2]
    return derivative


def _ring_coordinate(points, curve):
    """Return arc length (radians) at the nearest square-root-count grid point."""
    chords = np.linalg.norm(np.roll(curve, -1, axis=0) - curve, axis=1)
    if chords.sum() == 0:
        return np.full(len(points), np.nan)
    arc = 2 * np.pi * np.r_[0., np.cumsum(chords[:-1])] / chords.sum()
    return arc[cdist(points, curve, metric="sqeuclidean").argmin(axis=1)]


def _projection_share(residual, direction):
    """Fraction of pooled test residual energy along a per-window direction."""
    energy = np.sum(residual**2)
    norm = np.linalg.norm(direction, axis=1)
    if energy == 0 or np.any(norm == 0):
        return np.nan
    component = np.einsum("ij,ij->i", residual, direction) / norm
    return np.sum(component**2) / energy


def _predictors(session, n_interior):
    # Epoch boundaries are recorded independently of the observations in each fold.
    breaks = np.linspace(session.wake_start, session.wake_stop, n_interior + 2)
    degree = 3
    knots = np.r_[np.repeat(breaks[0], degree), breaks, np.repeat(breaks[-1], degree)]
    other = session.counts[:, session.unit_group == "other"]
    return {
        "ahv": np.column_stack((session.ahv, np.abs(session.ahv))),
        "time": BSpline.design_matrix(session.t, knots, degree).toarray(),
        "other": np.sqrt(other, dtype=np.float64),
    }


def _r2_block(groups, residual, train, score_rows, alpha, *, adjusted):
    """Pool unit-wise SSE and scatter, then contrast each nested model."""
    target = residual[score_rows]
    scatter = np.sum((target - target.mean(axis=0)) ** 2) if len(target) else 0.

    def r2_without(omit):
        if not len(train) or scatter == 0:
            return np.nan
        columns = [v for name, v in groups.items() if name != omit]
        x = np.column_stack([v[train] for v in columns])
        model = Ridge(alpha=alpha).fit(x, residual[train])
        x_score = x if adjusted else np.column_stack([v[score_rows] for v in columns])
        unexplained = np.sum((target - model.predict(x_score)) ** 2) / scatter
        if adjusted:
            # The spline columns sum to the intercept. Some have no support in
            # these training blocks. Only independent predictors contribute to p.
            n = len(train)
            p = np.linalg.matrix_rank(np.column_stack((np.ones(n), x))) - 1
            if n <= p + 1:
                return np.nan
            unexplained *= (n - 1) / (n - p - 1)
        return 1 - unexplained

    full = r2_without(None)
    return {"all_r2": full, **{f"{name}_unique_r2": full - r2_without(name)
                              for name in groups}}


def _regression_shares(groups, residual, train, test, alpha):
    """Score drift on sampled training rows and the time-free model on test rows."""
    primary = _r2_block(groups, residual, train, train, alpha, adjusted=True)
    transferable = {name: groups[name] for name in ("ahv", "other")}
    secondary = _r2_block(transferable, residual, train, test, alpha, adjusted=False)
    return {**{f"in_sample_adj_{k}": v for k, v in primary.items()},
            **{f"held_out_{k}": v for k, v in secondary.items()}}


def _analyze_counts(ctx, counts, train, test, groups, reg_train, reg_test):
    theta, opts = ctx.session.theta, ctx.cfg["decoders"]
    orders = audit.hd_variance_share(counts, theta, train, test,
                                     k_max=opts["tuning_harmonics_max"])["K"]
    y = np.sqrt(counts, dtype=np.float64)
    coef = _fit_curve(theta[train], y[train], orders)
    basis = audit._design(theta, orders.max())
    fitted = basis @ coef
    residual = y - fitted
    tangent = basis[test] @ _derivative_coefficients(coef)
    scores = _regression_shares(groups, residual, reg_train, reg_test, opts["ridge_alpha"])
    scores.update(tangent_frac=_projection_share(residual[test], tangent),
                  gain_frac=_projection_share(residual[test], fitted[test]))
    return coef, scores


def _ring_scores(ctx, data, counts, coef):
    """Calibrate on the tuning rows and score every window in the test block."""
    grid = np.linspace(0., 2 * np.pi, ctx.cfg["decoders"]["n_angle_bins"], endpoint=False)
    curve = audit._design(grid, (len(coef) - 1) // 2) @ coef
    points = np.sqrt(counts[np.r_[data.train_idx, data.test_idx]], dtype=np.float64)
    coord = _ring_coordinate(points, curve)
    if not np.isfinite(coord).all():
        return dict(ring_n_train=0, ring_n_test=0, ring_winding=np.nan,
                    ring_winding_ambiguous=None, ring_readout_status="undefined arc length",
                    ring_rigid_mae_deg=np.nan, ring_monotone_mae_deg=np.nan, ring_radial_cv=np.nan)
    n = len(data.train_idx)
    z = np.column_stack((np.cos(coord), np.sin(coord)))
    winding = winding_report(z[n:], data.theta_test)
    scores = common.score_code(ctx, z[:n], z[n:], data.theta_train, np.ones(n, dtype=bool),
                               ["rigid", "monotone"])
    errors = {f"ring_{name}_mae_deg": sector_balanced_mae(
        scores[name], data.theta_test, ctx.cfg["splits"]["n_sectors"])
        for name in ("rigid", "monotone")}
    return dict(ring_n_train=n, ring_n_test=len(data.test_idx),
                ring_winding=np.nan if winding["ambiguous"] else winding["winding"],
                ring_winding_ambiguous=winding["ambiguous"], ring_readout_status="ok",
                ring_radial_cv=scores["_radial_cv"], **errors)


def _dreimac_reference(ctx):
    """Read the separate Table 1 calibration and test scores, indexed by run."""
    path = ctx.out / "h1_table1.json"
    if not path.exists():
        return {}
    table = json.loads(path.read_text(encoding="utf-8"))
    provenance = table.get("provenance", {})
    if (provenance.get("nwb_sha256") != ctx.cfg["data"]["sha256"]
            or provenance.get("smoke") != ctx.smoke or not table.get("per_seed")):
        return {}
    folds = {(row["bin_s"], row["fold"]): row for row in table["rows"]}
    reference = {}
    for fit in table["per_seed"]:
        key = (fit["bin_s"], fit["fold"])
        row = folds[key]
        reference[(*key, fit["seed"])] = dict(
            dreimac_n_train=row["coordinate_n_train"], dreimac_n_test=row["coordinate_n_test"],
            dreimac_winding=np.nan if row["winding_ambiguous"] else row["winding_number"],
            dreimac_readout_status=row["readout_status"],
            dreimac_rigid_mae_deg=fit["dreimac_rigid_mae_deg"],
            dreimac_monotone_mae_deg=fit["dreimac_monotone_mae_deg"])
    return reference


def _fold_row(ctx, fold, groups, reference=None):
    session, opts = ctx.session, ctx.cfg["decoders"]
    width = ctx.cfg["data"]["bin_s"]
    counts = session.counts[:, session.unit_group == "adn"]
    usable = np.isfinite(session.ahv)
    fits = []
    for s in ctx.seeds:
        seed = common.seed_for(ctx, fold.k, s)
        data = common.prepare(ctx, fold, "natural", seed)
        train, test = data.train_idx, data.test_idx
        missing = np.count_nonzero(~usable[train])
        # AHV is required by both regression blocks. A missing training velocity
        # leaves this seed's regression undefined under the fixed sample size.
        reg_train = train if not missing else train[:0]
        reg_test = test[usable[test]]
        coef, real = _analyze_counts(ctx, counts, train, test, groups, reg_train, reg_test)
        surrogate = audit.poisson_surrogate(counts, session.theta, train, seed,
                                            k_max=opts["tuning_harmonics_max"])
        _, control = _analyze_counts(ctx, surrogate, train, test, groups, reg_train, reg_test)
        comparator = (reference or {}).get((width, fold.k, seed),
                                           {"dreimac_readout_status": "no matching Table 1 entry"})
        fits.append(dict(
            bin_s=width, fold=fold.k, seed=seed, n_tuning_train=len(train),
            n_poisson_train=len(train), n_test=len(test), n_reg_train=len(reg_train),
            n_reg_test=len(reg_test), ahv_dropped_train=missing,
            ahv_dropped_test=len(test) - len(reg_test),
            regression_status="missing training AHV" if missing else "ok",
            isotropic_frac=1 / counts.shape[1], ring_coordinate="label-informed", **real,
            **{f"poisson_{k}": v for k, v in control.items()},
            **_ring_scores(ctx, data, counts, coef), **comparator))

    frame = pd.DataFrame(fits)
    values = frame.select_dtypes(include="number").drop(columns=["bin_s", "fold", "seed"])
    # An undefined seed makes the corresponding summary undefined. Its status
    # and the other seed values stay visible in the individual records.
    row = dict(bin_s=width, fold=fold.k, n_seeds=len(fits), ring_coordinate="label-informed",
               **values.mean(skipna=False).to_dict(),
               **values.min(skipna=False).add_prefix("seed_min_").to_dict(),
               **values.max(skipna=False).add_prefix("seed_max_").to_dict())
    for key in ("regression_status", "ring_readout_status", "dreimac_readout_status"):
        row[key] = " / ".join(frame[key].unique())
    flags = frame["ring_winding_ambiguous"]
    row["ring_winding_ambiguous"] = None if flags.isna().any() else bool(flags.any())
    return row, fits


def _latex_panel(row, fits):
    """Typeset one fold with each seed and its across-seed summary."""
    columns = ["Measure", "Source", *(f"Seed {fit['seed']}" for fit in fits),
               "Mean [min, max]"]
    caption = (f"ADn residuals at {1000 * row['bin_s']:g} ms, fold {row['fold']}. "
               "Unique shares subtract the reduced model score from the full model score. "
               "The label-informed ring and the Table~1 DREiMac coordinate use different "
               "calibration and test windows, so their comparison is descriptive.")
    # The report's resulttable already owns a float and caption. A bare input
    # gets the Table 1b caption without advancing the main table counter.
    lines = [r"\noindent\begin{minipage}{\linewidth}\footnotesize", r"\makeatletter",
             r"\@ifundefined{@captype}{\@makecaption{\tablename~1b}}{\@firstofone}%",
             rf"{{{caption}}}\par", r"\makeatother\smallskip\centering",
             r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{ll" + "r" * (len(columns) - 2) + "}",
             r"\toprule", " & ".join(columns) + r" \\"]

    def section(title):
        lines.extend([r"\midrule",
                      rf"\multicolumn{{{len(columns)}}}{{l}}{{\textit{{{title}}}}} \\"])

    def measure(label, population, key, fmt=".5f", scale=1):
        def value(record, field):
            v = record.get(field)
            return format(scale * v, fmt) if pd.notna(v) else "--"

        point = value(row, key)
        low, high = value(row, "seed_min_" + key), value(row, "seed_max_" + key)
        cells = [label, population, *(value(fit, key) for fit in fits), f"{point} [{low}, {high}]"]
        lines.append(" & ".join(cells) + r" \\")

    for title, prefix, names in (
        (r"In-sample adjusted $R^2$", "in_sample_adj_", ("ahv", "time", "other")),
        (r"Held-out $R^2$ (AHV and other units)", "held_out_", ("ahv", "other")),
    ):
        section(title)
        labels = {"ahv": "AHV", "time": "Session time", "other": "Other units"}
        metrics = [("All predictors", "all_r2"),
                   *((labels[n] + r", unique $\Delta R^2$", n + "_unique_r2") for n in names)]
        for label, key in metrics:
            measure(label, "Recorded", prefix + key)
            measure("", "Poisson", "poisson_" + prefix + key)
    section(r"Held-out residual energy (\%)")
    for label, key in (("Tangent", "tangent_frac"), ("Gain", "gain_frac")):
        measure(label, "Recorded", key, ".2f", 100)
        measure("", "Poisson", "poisson_" + key, ".2f", 100)
    measure("Isotropic reference", "Both", "isotropic_frac", ".2f", 100)
    section("Window counts")
    for label, key in (("Tuning and surrogate training", "n_tuning_train"),
                       ("Regression training", "n_reg_train"), ("Regression test", "n_reg_test"),
                       ("Missing AHV, training", "ahv_dropped_train"),
                       ("Missing AHV, test", "ahv_dropped_test")):
        measure(label, "Both", key, "g")
    section("Population coordinates")
    for label, key, fmt in (("Calibration windows", "n_train", "g"),
                            ("Test windows", "n_test", "g"), ("Winding", "winding", "g"),
                            ("Rigid MAE (deg)", "rigid_mae_deg", ".2f"),
                            ("Monotone MAE (deg)", "monotone_mae_deg", ".2f")):
        measure(label, "Ring", "ring_" + key, fmt)
        measure("", "DREiMac", "dreimac_" + key, fmt)
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", r"\end{minipage}"])


def _save_table(ctx, rows, per_seed):
    frames = [pd.DataFrame(per_seed).assign(row_type="seed"),
              pd.DataFrame(rows).assign(row_type="mean")]
    table = pd.concat(frames, ignore_index=True).astype({"seed": "Int64"})
    table.to_csv(ctx.out / "h1_residuals.csv", index=False)
    panels = []
    for row in rows:
        fits = [f for f in per_seed if (f["bin_s"], f["fold"]) == (row["bin_s"], row["fold"])]
        panels.append(_latex_panel(row, fits))
    (ctx.out / "h1_residuals.tex").write_text("\n\\par\\medskip\n".join(panels) + "\n",
                                               encoding="utf-8")


def main() -> None:
    """Write Table 1b for every registered seed, with fold means and ranges."""
    ctx = common.setup(common.parse_args(__doc__))
    if ctx.cfg["decoders"]["poisson_alpha"] != load_config()["decoders"]["poisson_alpha"]:
        raise ValueError("tgml.audit uses the registered Poisson penalty")
    rows, per_seed = [], []
    reference = _dreimac_reference(ctx)
    # Per-unit Poisson GLMs repeatedly solve small systems at each harmonic order.
    with threadpool_limits(limits=1):
        for width in ctx.cfg["audit"]["bin_widths_s"]:
            current = _width_context(ctx, width)
            groups = _predictors(current.session, ctx.cfg["audit"]["residual_time_knots"])
            for k in current.fold_ids:
                row, fits = _fold_row(current, current.folds[k], groups, reference)
                rows.append(row)
                per_seed.extend(fits)
    _save_table(ctx, rows, per_seed)

    def records(items):
        frame = pd.DataFrame(items)
        return frame.astype(object).where(frame.notna(), None).to_dict("records")

    common.save_json(ctx, "h1_residuals", dict(
        rows=records(rows), per_seed=records(per_seed),
        training="One registered natural draw per fold and seed supplies the tuning, "
                 "surrogate rate estimation, residual regression and ring calibration rows. "
                 "Tuning and regression sample counts apply to both recorded and surrogate data.",
        tuning="Per-unit Fourier OLS orders selected within the sampled training rows, "
               "separately for recorded and surrogate square-root counts.",
        regression="Ridge on predictor columns in their native units, with an intercept. "
                   "R-squared pools SSE and per-unit centered scatter on the scoring rows. "
                   "In-sample scores use 1 - (1 - R2)(n - 1)/(n - p - 1), with n training "
                   "windows and p = rank([1, X_train]) - 1 for each full or reduced model. "
                   "Held-out scores use ordinary R-squared for AHV and other units. Each "
                   "unique share is the full score minus the corresponding reduced score. "
                   "Missing training AHV leaves regression undefined for that draw. "
                   "Test windows with missing AHV are counted and excluded from regression.",
        surrogate="Independent ADn Poisson draws along the observed angles with training-fitted "
                  "rates. AHV, session time and the other units are the recorded predictors.",
        ring="Label-informed Fourier curve. Nearest grid point and normalized closed-curve "
             "arc length use only activity at inference. Winding and sector-balanced MAE "
             "use the full tracking-valid test block.",
        dreimac="Descriptive reference from the matching bin width, fold and seed in "
                "h1_table1.json in the output directory, when available. Its covered "
                "density-filtered calibration and test windows differ from the ring's.",
        summary="Arithmetic means and min-max over the registered seeds within each fold. "
                "An undefined seed value propagates to the summary for that measure."))
    print(f"Wrote {len(rows)} Table 1b row(s) to {ctx.out}")


if __name__ == "__main__":
    main()
