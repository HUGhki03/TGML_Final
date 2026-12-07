"""H2 models by readout and H5 coverage and symmetry on the same blocked fits."""

from collections import defaultdict
from dataclasses import replace
import fcntl
from functools import lru_cache
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
import torch

if __package__:
    from . import common
else:  # Direct script invocation from the checkout.
    import common

from tgml import audit
from tgml.data import preprocess
from tgml.decoders import harmonics
from tgml.models import encode
from tgml.reference import embed_out_of_sample
from tgml.splits import sector_of
from tgml.stats import (block_ids, classify_gap, decision_row, holm,
                        paired_block_bootstrap, sb_mae_from_errors)
from tgml.surrogate import last_surrogate_info, symmetrized_surrogate


COVERAGES = ("natural", "balanced", "13to1")
ARMS = ("ae", "grae", "sup", "hybrid")
READOUTS = ("rigid", "monotone", "knn", "affine", "head")
BASELINES = ("pca", "phate", "ridge", "bayes", "chance", "shifted")
# The proposal fixes the conditional-mean harmonics separately from R0's.
ARC_HARMONICS = 6


def _inverse_weights(theta, n_sectors):
    sectors = sector_of(theta, n_sectors)
    weight = 1.0 / np.bincount(sectors, minlength=n_sectors)[sectors]
    return weight / weight.mean()


def _surrogate_data(ctx, data, counts):
    prep = ctx.cfg["preprocess"]
    x = preprocess(counts, data.train_idx, prep["mode"], prep["zscore_var_floor"])
    return replace(data, X_train=x[data.train_idx], X_val=x[data.val_idx],
                   X_test=x[data.test_idx])


def _pca_recon_mse(ctx, data):
    # The scored PCA code uses the same five-neighbor extension as PHATE.
    pca = PCA(n_components=ctx.cfg["phate"]["n_components"], svd_solver="full")
    z = pca.fit_transform(data.X_train)
    test = embed_out_of_sample(data.X_train, z, data.X_test, ctx.cfg["readouts"]["embed_knn"])
    return float(np.mean((pca.inverse_transform(test) - data.X_test) ** 2))


def _score_population(ctx, data, seed, surrogate):
    """Score all applicable readouts on one shared training draw."""
    labeled = np.ones(len(data.train_idx), dtype=bool)
    timer_start = len(ctx.fit_times)
    y = common.fit_reference(ctx, data, seed)
    arms = ["ae", "grae"] if surrogate else list(ARMS)
    fits = common.fit_arms(ctx, data, arms, labeled, seed, y_ref=y)
    if data.design == "13to1" and not surrogate:
        weights = _inverse_weights(data.theta_train, ctx.cfg["splits"]["n_sectors"])
        fits["sup_iw"] = common.fit_arms(ctx, data, ["sup"], labeled, seed,
                                        sup_weight=weights)["sup"]
        ctx.fit_times[-1]["model"] = "sup_iw"

    scores, codes, recon = {}, {}, {}
    for arm, fit in fits.items():
        z_train, z_test = encode(fit, data.X_train), encode(fit, data.X_test)
        codes[arm] = z_test
        scores[arm] = common.score_code(ctx, z_train, z_test, data.theta_train,
                                        labeled, trained=fit)
        with torch.no_grad():
            x_hat = fit.model.decoder(torch.from_numpy(z_test).float()).numpy()
        recon[arm] = float(np.mean((x_hat - data.X_test) ** 2))
        if arm == "grae":
            grae_code = (z_train, z_test)

    if not surrogate:
        scores.update(common.baselines(ctx, data, labeled, seed, grae_code, y))
        recon["pca"] = _pca_recon_mse(ctx, data)
    for timing in ctx.fit_times[timer_start:]:
        timing["population"] = "surrogate" if surrogate else "real"
    return scores, codes, recon


def _collect(ctx):
    records, diagnostics, geometries, surrogate_rules = [], [], [], []
    arrays, panels = {}, {}
    n_sector = ctx.cfg["splits"]["n_sectors"]
    width = ctx.cfg["splits"]["imbalanced"]["scarce_width"]
    raw = ctx.session.counts[:, ctx.session.unit_group == "adn"]
    for k in ctx.fold_ids:
        fold = ctx.folds[k]
        theta, t = ctx.session.theta[fold.test_idx], ctx.session.t[fold.test_idx]
        arrays.update({f"f{k}_theta": theta, f"f{k}_t": t, f"f{k}_test_idx": fold.test_idx})
        for s in ctx.seeds:
            seed = common.seed_for(ctx, k, s)
            # Fit one common tuning template on the guarded training blocks.
            # All coverages see the same Poisson realization on the same clock.
            synthetic = symmetrized_surrogate(raw, ctx.session.theta, fold.train_idx, seed)
            surrogate_rules.append(dict(fold=k, seed=seed, **last_surrogate_info))
            for coverage in COVERAGES:
                data = common.prepare(ctx, fold, coverage, seed, s % (n_sector // width))
                prefix = f"f{k}_s{s}_{coverage}"
                arrays[prefix + "_train_idx"] = data.train_idx
                occupancy = np.bincount(sector_of(data.theta_train, n_sector), minlength=n_sector)
                for surrogate in (False, True):
                    fit_data = _surrogate_data(ctx, data, synthetic) if surrogate else data
                    scores, codes, recon = _score_population(ctx, fit_data, seed, surrogate)
                    # This label-scored diagnostic is shared by encoders fitted
                    # on identical counts and is computed after training.
                    fisher = _fisher_shares(ctx, data, synthetic if surrogate else raw)
                    for arm, values in scores.items():
                        model = "surrogate_" + arm if surrogate else arm
                        base = dict(fold=k, seed=seed, seed_index=s, coverage=coverage, model=model)
                        for readout, pred in values.items():
                            if readout == "_radial_cv":
                                continue
                            records.append(dict(**base, readout=readout, pred=pred, theta=theta, t=t))
                            arrays[f"{prefix}_{model}_{readout}"] = pred
                        diagnostics.append(dict(**base, n=len(t), radial_cv=values.get("_radial_cv"),
                                                recon_mse=recon.get(arm)))
                        if arm in codes:
                            arrays[f"{prefix}_{model}_code"] = codes[arm]
                            geometries.append(dict(**base, t=t, theta=theta, z=codes[arm],
                                                   q=occupancy / occupancy.sum(), F_s=fisher))
                            if k == ctx.fold_ids[0] and s == ctx.seeds[0]:
                                panels[coverage, model] = (codes[arm], theta)
                print(f"Completed fold {k}, seed {seed}, {coverage}", flush=True)
    return records, diagnostics, geometries, surrogate_rules, arrays, panels


def _condition(records, coverage):
    return [r for r in records if r["coverage"] == coverage]


def _table(ctx, records, diagnostics, surrogate=False):
    rows = []
    for coverage in COVERAGES:
        store = _condition(records, coverage)
        models = ["surrogate_ae", "surrogate_grae"] if surrogate else [
            *ARMS, *(["sup_iw"] if coverage == "13to1" else []), *BASELINES]
        for model in models:
            row = dict(coverage=coverage, model=model, **dict.fromkeys(READOUTS))
            names = {r["readout"] for r in store if r["model"] == model}
            for name in sorted(names):
                err, theta, _ = common.pooled_errors(store, model, name)
                row["head" if name == "direct" else name] = sb_mae_from_errors(
                    err, theta, n_sectors=ctx.cfg["splits"]["n_sectors"])
            diag = [d for d in diagnostics if d["coverage"] == coverage and d["model"] == model]
            for key in ("recon_mse", "radial_cv"):
                row[key] = (None if diag[0][key] is None else
                            float(np.average([d[key] for d in diag], weights=[d["n"] for d in diag])))
            rows.append(row)
    return rows


def _contrast_panel(gaps, ci):
    interval = rf"Estimate [{ci:.0%} CI]".replace("%", r"\%")
    lines = [r"\begin{tabular}{l rll rll}", r"\toprule",
             r"\multicolumn{7}{c}{Paired contrasts at natural coverage (degrees)} \\",
             r" & \multicolumn{3}{c}{GRAE} & \multicolumn{3}{c}{AE} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             f"Gap & {interval} & Classification & Fold range & "
             f"{interval} & Classification & Fold range" + r" \\", r"\midrule"]
    for key in ("G_I", "G_O", "G_M"):
        cells = ["$" + key + "$"]
        for arm in ("grae", "ae"):
            gap = gaps[arm][key]
            low, high = gap["fold_range"]
            cells.extend((f"{gap['diff']:.2f} [{gap['lo']:.2f}, {gap['hi']:.2f}]",
                          gap["classification"], f"[{low:.2f}, {high:.2f}]"))
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}"])


def _save_table(ctx, rows, gaps):
    table = pd.DataFrame(rows)
    table.to_csv(ctx.out / "h2_table2.csv", index=False)
    labels = {"ae": "AE", "grae": "GRAE", "sup": "Supervised AE", "hybrid": "Hybrid",
              "sup_iw": "Weighted supervised AE", "pca": "PCA-2", "phate": "PHATE-2",
              "ridge": "Ridge", "bayes": "Bayes", "chance": "Chance", "shifted": "Shifted labels"}
    printed = table.assign(model=table.model.map(labels),
                           coverage=table.coverage.map({"natural": "Natural", "balanced": "Balanced",
                                                        "13to1": "13:1"}))
    printed.loc[table.coverage.duplicated(), "coverage"] = ""
    printed.columns = ["Coverage", "Model", "Rigid", "Monotone", "kNN", "Affine",
                       "Head/direct", "Recon. MSE", "Radial CV"]
    tex = printed.to_latex(index=False, escape=True, na_rep="--", float_format="%.2f",
                           formatters={"Recon. MSE": "{:.3f}".format, "Radial CV": "{:.3f}".format})
    # The report puts this snippet in an adjustbox. An outer tabular keeps
    # the contrast panel beneath the readouts within that horizontal box.
    panel = _contrast_panel(gaps, ctx.cfg["stats"]["ci"])
    stacked = "\n".join((r"\begin{tabular}{@{}c@{}}", tex.rstrip(), r"\\[0.6ex]",
                         panel, r"\end{tabular}", ""))
    (ctx.out / "h2_table2.tex").write_text(stacked, encoding="utf-8")


def _bootstrap(ctx, pair):
    cfg = ctx.cfg["stats"]
    result = paired_block_bootstrap(*pair, block_s=cfg["block_s"], n_boot=cfg["n_boot"],
                                   seed=ctx.cfg["seeds"]["base"], margin=cfg["margin_deg"],
                                   ci=cfg["ci"])
    result.pop("boot")
    result["classification"] = classify_gap(result["lo"], result["hi"], cfg["margin_deg"])
    return result


def _estimate(pair):
    a, b, theta, _ = pair
    return sb_mae_from_errors(a-b, theta)


def _spread(ctx, records, pair_fn):
    per_fold = {k: _estimate(pair_fn([r for r in records if r["fold"] == k])) for k in ctx.fold_ids}
    per_seed = {s: _estimate(pair_fn([r for r in records if r["seed_index"] == s])) for s in ctx.seeds}
    margin = ctx.cfg["stats"]["margin_deg"]
    return dict(by_fold=per_fold, by_seed_index=per_seed,
                unstable_across_folds=min(per_fold.values()) < margin < max(per_fold.values()))


def _gaps(ctx, store, arm):
    gaps = {}
    margin = ctx.cfg["stats"]["margin_deg"]
    for key, a, b in [
        ("G_I", (arm, "knn"), ("sup", "knn")),
        ("G_O", (arm, "monotone"), (arm, "knn")),
        ("G_M", (arm, "rigid"), (arm, "monotone")),
    ]:
        spread = common.contrast_spread(store, a, b, margins=(-margin, margin))
        gaps[key] = dict(**_bootstrap(ctx, common.paired_pooled(store, a, b)), **spread,
                         minuend=a, subtrahend=b, by_seed_index=spread["by_seed"],
                         unstable_across_folds=spread["unstable"])
    bounds = [(gaps[key]["lo"], gaps[key]["hi"]) for key in ("G_I", "G_O", "G_M")]
    notes = [f"{key} is unstable across folds." for key, gap in gaps.items() if gap["unstable"]]
    gaps["decision_row"] = decision_row(*bounds, margin=margin)
    gaps["decision_row_notes"] = notes
    return gaps


def _planned_contrasts(ctx, store, grae_gaps):
    """Reuse each bootstrap interval and assess the directional +margin claim."""
    margin = ctx.cfg["stats"]["margin_deg"]

    def component(key, tail):
        gap = grae_gaps[key]
        a, b = gap["minuend"], gap["subtrahend"]
        return dict(diff=gap["diff"], lo=gap["lo"], hi=gap["hi"], p_raw=gap[tail],
                    minuend=a, subtrahend=b,
                    **common.contrast_spread(store, a, b, margins=(margin,)))

    c1 = component("G_I", "p_below_margin")
    ordering = component("G_O", "p_below_margin")
    metric = component("G_M", "p_above_margin")
    # The intersection-union test requires both directional components.
    c2 = dict(G_O=ordering, G_M=metric, p_raw=max(ordering["p_raw"], metric["p_raw"]),
              unstable=ordering["unstable"] or metric["unstable"])
    return c1, c2


def _scarce_pairs(records, model, readout, n_sector, width):
    """Match seeds and windows across coverages, then keep each placement's quadrant."""
    balanced_arm = "sup" if model == "sup_iw" else model
    by_placement = defaultdict(list)
    for r in records:
        if r["coverage"] not in ("balanced", "13to1") or r["readout"] != readout:
            continue
        expected = balanced_arm if r["coverage"] == "balanced" else model
        if r["model"] == expected:
            placement = r["seed_index"] % (n_sector // width)
            by_placement[placement].append(dict(r, model=r["coverage"]))
    parts = []
    for placement, rows in sorted(by_placement.items()):
        a, b, theta, t = common.paired_pooled(rows, ("13to1", readout), ("balanced", readout))
        mask = sector_of(theta, n_sector) // width == placement
        if np.unique(sector_of(theta[mask], n_sector)).size != width:
            raise ValueError(f"Missing held-out sector for scarce placement {placement}")
        parts.append((a[mask], b[mask], theta[mask], t[mask]))
    joined = [np.concatenate(v) for v in zip(*parts, strict=True)]
    order = np.argsort(joined[3])
    return tuple(v[order] for v in joined)


def _scarce_penalties(ctx, records):
    n_sector = ctx.cfg["splits"]["n_sectors"]
    width = ctx.cfg["splits"]["imbalanced"]["scarce_width"]
    methods = sorted({(r["model"], r["readout"]) for r in records
                      if r["coverage"] == "13to1" and not r["model"].startswith("surrogate_")})
    penalties = []
    for model, readout in methods:
        def pair(rows):
            return _scarce_pairs(rows, model, readout, n_sector, width)
        penalties.append(dict(model=model, readout=readout, **_bootstrap(ctx, pair(records)),
                              **_spread(ctx, records, pair)))
    return penalties


def _fourier_derivative(basis):
    """Differentiate the interleaved cosine and sine columns with respect to radians."""
    k = np.arange(1, (basis.shape[1] + 1) // 2)
    derivative = np.zeros_like(basis)
    derivative[:, 1::2] = -basis[:, 2::2] * k
    derivative[:, 2::2] = basis[:, 1::2] * k
    return derivative


def _fisher_shares(ctx, data, counts):
    """Sector-integrated speed of the population's fitted sqrt-count curves."""
    decoder = ctx.cfg["decoders"]
    k_max = decoder["tuning_harmonics_max"]
    # The audit selects each OLS order inside train_idx. Its separate validation
    # scores are discarded; only these training-selected orders enter the refit.
    # As in H1, avoid starting a thread team for each small per-unit GLM.
    with threadpool_limits(limits=1):
        orders = audit.hd_variance_share(counts, ctx.session.theta, data.train_idx,
                                         data.val_idx, k_max=k_max)["K"]
    x = audit._design(data.theta_train, k_max)
    y = np.sqrt(counts[data.train_idx], dtype=np.float64)
    coefs = np.zeros((x.shape[1], len(orders)))
    for k in np.unique(orders):
        cols = orders == k
        features = slice(0, 2*k + 1)
        coefs[features, cols] = np.linalg.lstsq(x[:, features], y[:, cols], rcond=None)[0]

    n_bins = decoder["n_angle_bins"]
    n_sector = ctx.cfg["splits"]["n_sectors"]
    if n_bins % n_sector:
        raise ValueError("Fisher-speed quadrature needs equal numbers of bins per sector")
    grid = (np.arange(n_bins) + 0.5) * (2 * np.pi / n_bins)
    velocity = _fourier_derivative(audit._design(grid, k_max)) @ coefs
    speed = np.linalg.norm(velocity, axis=1)
    # The common angular bin width cancels when normalizing midpoint integrals.
    lengths = speed.reshape(n_sector, -1).sum(axis=1)
    if not np.all(lengths > 0):
        raise ValueError("Fisher-speed shares require a varying population tuning curve")
    return lengths / lengths.sum()


@lru_cache(maxsize=None)
def _arc_quadrature(n_sector, order):
    # Gauss–Legendre quadrature integrates the speed, including the final sector.
    nodes, weights = np.polynomial.legendre.leggauss(32)
    half_width = np.pi / n_sector
    grid = (2*np.arange(n_sector)[:, None] + 1 + nodes) * half_width
    basis = harmonics(grid.ravel(), order)
    return _fourier_derivative(basis), weights * half_width


def _arc_shares(coefs, n_sector):
    """Integrate a Fourier conditional-mean curve with (..., 2K+1, 2) coefficients."""
    derivative, weights = _arc_quadrature(n_sector, (coefs.shape[-2] - 1) // 2)
    velocity = derivative @ coefs
    speed = np.hypot(velocity[..., 0], velocity[..., 1])
    lengths = speed.reshape(*speed.shape[:-1], n_sector, len(weights)) @ weights
    if np.any(lengths <= 0):
        raise ValueError("A collapsed conditional-mean curve has undefined log arc share")
    return lengths / lengths.sum(axis=-1, keepdims=True)


def _gamma(q, m):
    # Partial out sector and fit-condition intercepts on the complete grid.
    def residual(v):
        v = np.log(v)
        return v - v.mean(axis=-1, keepdims=True) - v.mean(axis=-2, keepdims=True) + v.mean(
            axis=(-1, -2), keepdims=True)
    x, y = residual(q), residual(m)
    denominator = np.sum(x*x)
    if denominator <= np.finfo(float).eps:
        raise ValueError("Coverage provides no occupancy variation after removing fixed effects")
    return np.sum(x*y, axis=(-1, -2)) / denominator


def _gamma_fold(ctx, rows):
    """Bootstrap a common balanced test sample for all fitted codes in a fold."""
    fold = rows[0]["fold"]
    theta, t = rows[0]["theta"], rows[0]["t"]
    if any(not (np.array_equal(r["theta"], theta) and np.array_equal(r["t"], t)) for r in rows):
        raise ValueError("GRAE arc-share conditions require identical test windows in each fold")
    n_sector = ctx.cfg["splits"]["n_sectors"]
    sectors = sector_of(theta, n_sector)
    n = np.bincount(sectors, minlength=n_sector).min()
    if n == 0:
        raise ValueError(f"Cannot balance held-out sectors for fold {fold}")
    # Use separate random streams for selecting windows and resampling blocks.
    sample_seed, boot_seed = np.random.SeedSequence(common.seed_for(ctx, fold, 0)).spawn(2)
    rng = np.random.default_rng(sample_seed)
    keep = np.sort(np.concatenate([rng.choice(np.flatnonzero(sectors == s), n, replace=False)
                                   for s in range(n_sector)]))
    x = harmonics(theta[keep], ARC_HARMONICS)
    z = np.column_stack([r["z"][keep] for r in rows])
    blocks = block_ids(t, ctx.cfg["stats"]["block_s"])
    n_blocks = blocks.max() + 1
    block = blocks[keep]
    # Block cross-products suffice to refit the curve for each paired resample.
    grams, rhs = [], []
    for b in range(n_blocks):
        xb = x[block == b]
        grams.append(xb.T @ xb)
        rhs.append(xb.T @ z[block == b])
    grams, rhs = np.stack(grams), np.stack(rhs)
    p = x.shape[1]
    n_boot = ctx.cfg["stats"]["n_boot"]
    rng = np.random.default_rng(boot_seed)
    weights = rng.multinomial(n_blocks, np.full(n_blocks, 1/n_blocks), size=n_boot)
    weights = np.vstack((np.ones(n_blocks), weights))
    shares = []
    for start in range(0, len(weights), 32):
        w = weights[start:start+32]
        gram = (w @ grams.reshape(n_blocks, -1)).reshape(-1, p, p)
        target = (w @ rhs.reshape(n_blocks, -1)).reshape(-1, p, z.shape[1])
        if np.any(np.linalg.matrix_rank(gram) != p):
            raise ValueError(f"Unidentified Fourier curve in fold {fold} block resampling")
        coef = np.linalg.solve(gram, target).reshape(-1, p, len(rows), 2)
        shares.append(_arc_shares(coef.swapaxes(1, 2), n_sector))
    return np.concatenate(shares), keep


def _fisher_comparison(row, m):
    fisher = row["F_s"]
    rho, slope = None, None
    # A flat Fisher profile has neither a rank correlation nor a log slope.
    if np.ptp(fisher) > 0:
        x = np.log(fisher)
        x -= x.mean()
        y = np.log(m)
        slope = float(x @ (y - y.mean()) / (x @ x))
        if np.ptp(m) > 0:
            rho = float(spearmanr(fisher, m).statistic)
    return dict(model=row["model"], coverage=row["coverage"], fold=row["fold"], seed=row["seed"],
                m=m.tolist(), F_s=fisher.tolist(), spearman_rho=rho, log_log_slope=slope)


def _fisher_summary(rows):
    summary = {}
    for coverage in COVERAGES:
        grae = [r for r in rows if r["model"] == "grae" and r["coverage"] == coverage]
        values = {"n_fits": len(grae)}
        for name in ("spearman_rho", "log_log_slope"):
            sample = [r[name] for r in grae]
            values[name] = (dict(mean=float(np.mean(sample)), min=min(sample), max=max(sample))
                            if None not in sample else dict.fromkeys(("mean", "min", "max")))
        summary[coverage] = values
    return dict(sectors=rows, grae_by_coverage=summary)


def _geometry_effects(ctx, geometries, arrays):
    # Each fit-condition has one observed q and m per sector. Never average
    # unaligned latent coordinates across seeds or folds.
    ordered, draws, fisher_rows = [], [], []
    for fold in ctx.fold_ids:
        rows = [r for r in geometries if r["fold"] == fold]
        grae = [r for r in rows if r["model"] == "grae"]
        shares, keep = _gamma_fold(ctx, grae)
        arrays[f"f{fold}_arc_test_idx"] = ctx.folds[fold].test_idx[keep]
        ordered.extend(grae)
        draws.append(shares)
        fisher_rows.extend(_fisher_comparison(r, m) for r, m in zip(grae, shares[0], strict=True))

        # Only real GRAE needs bootstrap replicates for gamma. All remaining
        # codes need the observed arc shares on that same held-out sample.
        design = harmonics(grae[0]["theta"][keep], ARC_HARMONICS)
        for row in rows:
            if row["model"] != "grae":
                coefs = np.linalg.lstsq(design, row["z"][keep], rcond=None)[0]
                m = _arc_shares(coefs, ctx.cfg["splits"]["n_sectors"])
                fisher_rows.append(_fisher_comparison(row, m))
    shares = np.concatenate(draws, axis=1)
    q = np.array([r["q"] for r in ordered])
    gamma = _gamma(q, shares)
    tail = (1-ctx.cfg["stats"]["ci"])/2
    lo, hi = np.quantile(gamma[1:], [tail, 1-tail])
    def subgroup(indices):
        return float(_gamma(q[indices], shares[0, indices]))
    occupancy = dict(estimate=float(gamma[0]), lo=float(lo), hi=float(hi),
                n_boot=len(gamma)-1, harmonics=ARC_HARMONICS,
                model="real GRAE", condition="fold, seed and coverage",
                bootstrap="Paired time blocks within fold on the shared sector-balanced test sample",
                by_fold={k: subgroup([i for i, r in enumerate(ordered) if r["fold"] == k])
                         for k in ctx.fold_ids},
                by_seed_index={s: subgroup([i for i, r in enumerate(ordered)
                                            if r["seed"] == common.seed_for(ctx, r["fold"], s)])
                               for s in ctx.seeds},
                sectors=[dict(fold=r["fold"], seed=r["seed"], coverage=r["coverage"],
                              q=r["q"].tolist(), m=share.tolist())
                         for r, share in zip(ordered, shares[0], strict=True)])
    return occupancy, _fisher_summary(fisher_rows)


def _metric_pairs(store, model):
    return common.paired_pooled(store, (model, "rigid"), (model, "monotone"))


def _metric_difference(store):
    # Check both the within-code and across-population pairing on the wake clock.
    real, synthetic, theta, t = common.paired_pooled(store, ("grae", "rigid"),
                                                     ("surrogate_grae", "rigid"))
    a, b, theta_m, t_m = common.paired_pooled(store, ("grae", "monotone"),
                                              ("surrogate_grae", "monotone"))
    if not (np.array_equal(theta, theta_m) and np.array_equal(t, t_m)):
        raise ValueError("Rigid and monotone gaps were scored on different windows")
    return real - a, synthetic - b, theta, t


def _metric_comparison(ctx, records):
    comparisons = {}
    for coverage in COVERAGES:
        store = _condition(records, coverage)
        gaps = {}
        for name, fn in (("real", lambda rows: _metric_pairs(rows, "grae")),
                         ("surrogate", lambda rows: _metric_pairs(rows, "surrogate_grae")),
                         ("real_minus_surrogate", _metric_difference)):
            gaps[name] = dict(**_bootstrap(ctx, fn(store)), **_spread(ctx, store, fn))
        comparisons[coverage] = gaps
    return comparisons


def _figure(ctx, panels):
    models = (*ARMS, "surrogate_grae")
    labels = ("AE", "GRAE", "Supervised AE", "Hybrid", "Surrogate GRAE")
    fig, axes = plt.subplots(len(models), len(COVERAGES), figsize=(8, 11), layout="constrained")
    for i, (model, label) in enumerate(zip(models, labels, strict=True)):
        for j, coverage in enumerate(COVERAGES):
            ax = axes[i, j]
            common.plot_codes(ax, *panels[coverage, model], title="")
            # A square data range keeps equal scales and aligns the panel headers.
            xlim, ylim = np.array(ax.get_xlim()), np.array(ax.get_ylim())
            half_span = max(np.ptp(xlim), np.ptp(ylim)) / 2
            offsets = np.array([-half_span, half_span])
            ax.set(xlim=xlim.mean() + offsets, ylim=ylim.mean() + offsets)
            ax.set_xlabel("Code 1 (a.u.)" if i == len(models)-1 else "")
            ax.set_ylabel("Code 2 (a.u.)" if j == 0 else "")
            if j == 0:
                ax.text(-0.48, 0.5, label, fontsize=10, rotation=90,
                        ha="center", va="center", transform=ax.transAxes)
            if i == 0:
                ax.set_title({"natural": "Natural", "balanced": "Balanced", "13to1": "13:1"}[coverage])
    bar = fig.colorbar(axes[0, 0].collections[0], ax=axes, location="bottom",
                       shrink=0.55, pad=0.02, aspect=48)
    bar.set_ticks(np.linspace(0, 2*np.pi, 5), labels=["0", "90", "180", "270", "360"])
    bar.set_label("Measured head direction (°)")
    common.savefig(fig, ctx, "fig2_codes")
    plt.close(fig)


def _write_contrasts(out, c1, c2):
    """Merge the raw family and adjust only when all four contrasts exist."""
    raw_path = out / "contrasts.json"
    def write_atomic(path, payload):
        with tempfile.NamedTemporaryFile(mode="w", dir=out, delete=False, encoding="utf-8") as f:
            name = f.name
            try:
                json.dump(payload, f, indent=2, allow_nan=False)
                f.write("\n")
                f.flush()
                os.replace(name, path)
            finally:
                Path(name).unlink(missing_ok=True)

    # The directory inode is stable across atomic replacement of JSON files.
    fd = os.open(out, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        raw = json.loads(raw_path.read_text()) if raw_path.exists() else {}
        raw.update(C1=c1, C2=c2)
        write_atomic(raw_path, raw)
        family = ("C1", "C2", "C3", "C4")
        if all(k in raw for k in family):
            write_atomic(out / "contrasts_holm.json",
                         dict(zip(family, holm([raw[k] for k in family]), strict=True)))
    finally:
        os.close(fd)


def main() -> None:
    """Run H2 and H5 and export paired errors in degrees and held-out codes."""
    start = perf_counter()
    ctx = common.setup(common.parse_args(__doc__))
    records, diagnostics, geometries, rules, arrays, panels = _collect(ctx)
    rows = _table(ctx, records, diagnostics)
    natural = _condition(records, "natural")
    gaps = {arm: _gaps(ctx, natural, arm) for arm in ("grae", "ae")}
    gaps["C1"], gaps["C2"] = _planned_contrasts(ctx, natural, gaps["grae"])
    gamma, fisher = _geometry_effects(ctx, geometries, arrays)
    h5 = dict(gamma=gamma, fisher_speed=fisher, scarce_quadrant_penalties=_scarce_penalties(ctx, records),
              grae_metric_gap_deg=_metric_comparison(ctx, records),
              surrogate_readouts=_table(ctx, records, diagnostics, surrogate=True),
              surrogate_alignment=rules, surrogate_template="all guarded training-block windows",
              scarce_reference="balanced, same model and sectors (sup for sup_iw)")
    common.save_predictions(ctx, "h2_predictions", **arrays)
    common.save_json(ctx, "h2_gaps", gaps)
    _save_table(ctx, rows, gaps)
    common.save_json(ctx, "h2_table2", dict(
        rows=rows, error_unit="degrees", head_column="Angle head, or direct ridge/Bayes/chance decoder",
        diagnostics="Test-window weighted mean over fits; radial CV about each training center",
        figure_fold=ctx.fold_ids[0], figure_seed_index=ctx.seeds[0]))
    common.save_json(ctx, "h5_symmetry", h5)
    _figure(ctx, panels)
    g = gaps["grae"]
    _write_contrasts(ctx.out, gaps["C1"]["p_raw"], gaps["C2"]["p_raw"])
    times = [r["seconds"] for r in ctx.fit_times if r["model"] in (*ARMS, "sup_iw")]
    print(f"{len(times)} encoder fits, median {np.median(times):.3f} s per fit, "
          f"{perf_counter()-start:.1f} s total. {g['decision_row']}")


if __name__ == "__main__":
    main()
