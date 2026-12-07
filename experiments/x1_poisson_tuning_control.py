"""Exploratory, post hoc control for H5 using each recorded unit's tuning curve.

Run H2 first with the same config, mode, folds, and output directory. X1 reads
its per-window predictions and its H5 summary from that directory.
"""

from functools import partial
import hashlib
from inspect import signature
import json
from time import perf_counter

import numpy as np
import pandas as pd

if __package__:
    from . import common, h2_models_by_readouts as h2
else:
    import common
    import h2_models_by_readouts as h2

from tgml.stats import sb_mae_from_errors
from tgml.surrogate import _curves, symmetrized_surrogate


STATUS = "exploratory, post hoc (added 2026-12-07 after the stats review)"
STEM = "x1_poisson_tuning_control"
# H2 calls symmetrized_surrogate with its default binning.
H5_BINS = signature(symmetrized_surrogate).parameters["n_bins"].default
READOUTS = ("rigid", "monotone", "knn", "affine")
POPULATIONS = ("recorded", "asymmetric_poisson", "symmetrized")


def _surrogate_counts(counts, theta, train_idx, seed, n_bins=H5_BINS):
    """Draw (windows, units) counts along theta (radians) from unshifted curves."""
    centers, curves = _curves(counts[train_idx], theta[train_idx], n_bins)
    rates = np.column_stack([np.interp(theta, centers, curve, period=2 * np.pi)
                             for curve in curves.T])
    return np.random.default_rng(seed).poisson(rates)


def _score_control(ctx, data, seed):
    raw = ctx.session.counts[:, ctx.session.unit_group == "adn"]
    counts = _surrogate_counts(raw, ctx.session.theta, ctx.folds[data.fold].train_idx, seed)
    fit_data = h2._surrogate_data(ctx, data, counts)
    scores, _, _ = h2._score_population(ctx, fit_data, seed, surrogate=True)
    return scores


def _collect(ctx, archive):
    records = []
    for k in ctx.fold_ids:
        fold = ctx.folds[k]
        theta, t = ctx.session.theta[fold.test_idx], ctx.session.t[fold.test_idx]
        for name, expected in (("test_idx", fold.test_idx), ("theta", theta), ("t", t)):
            if not np.array_equal(archive[f"f{k}_{name}"], expected):
                raise ValueError(f"H2 test windows differ in fold {k} ({name})")
        for s in ctx.seeds:
            seed = common.seed_for(ctx, k, s)
            data = common.prepare(ctx, fold, "natural", seed)
            prefix = f"f{k}_s{s}_natural"
            if not np.array_equal(archive[prefix + "_train_idx"], data.train_idx):
                raise ValueError(f"H2 natural training rows differ in fold {k}, seed {seed}")
            scores = _score_control(ctx, data, seed)
            for arm in ("ae", "grae"):
                for name in READOUTS:
                    predictions = (
                        ("recorded", archive[f"{prefix}_{arm}_{name}"]),
                        ("asymmetric_poisson", scores[arm][name]),
                        ("symmetrized", archive[f"{prefix}_surrogate_{arm}_{name}"]),
                    )
                    for population, pred in predictions:
                        records.append(dict(fold=k, seed=seed, seed_index=s, model=population,
                                            arm=arm, readout=name, pred=pred, theta=theta, t=t))
    return records


def _metric_difference(rows, first, second):
    """Pair two rigid-minus-monotone window errors before resampling."""
    rigid_a, rigid_b, theta, t = common.paired_pooled(rows, (first, "rigid"), (second, "rigid"))
    mono_a, mono_b, theta_m, t_m = common.paired_pooled(
        rows, (first, "monotone"), (second, "monotone"))
    if not (np.array_equal(theta, theta_m) and np.array_equal(t, t_m)):
        raise ValueError("Rigid and monotone readouts have different test windows")
    return rigid_a - mono_a, rigid_b - mono_b, theta, t


def _summarize(ctx, records, h5):
    scores = {}
    for arm in ("ae", "grae"):
        rows = [r for r in records if r["arm"] == arm]
        scores[arm] = {}
        for pop in POPULATIONS:
            scores[arm][pop] = {}
            for readout in READOUTS:
                err, theta, _ = common.pooled_errors(rows, pop, readout)
                scores[arm][pop][readout] = sb_mae_from_errors(
                    err, theta, n_sectors=ctx.cfg["splits"]["n_sectors"])

    grae = [r for r in records if r["arm"] == "grae"]
    margin = ctx.cfg["stats"]["margin_deg"]
    gaps = {}
    for pop in POPULATIONS:
        gaps[pop] = {}
        for key, lhs, rhs in (("G_O", "monotone", "knn"), ("G_M", "rigid", "monotone")):
            a, b = (pop, lhs), (pop, rhs)
            spread = common.contrast_spread(grae, a, b, margins=(-margin, margin))
            interval = h2._bootstrap(ctx, common.paired_pooled(grae, a, b))
            if key == "G_M" and pop != "asymmetric_poisson":
                source = h5["grae_metric_gap_deg"]["natural"][
                    "real" if pop == "recorded" else "surrogate"]
                for field in ("diff", "lo", "hi"):
                    if not np.isclose(source[field], interval[field], rtol=0, atol=1e-9):
                        raise ValueError(f"H5 and H2 disagree on {pop} G_M {field}")
                    interval[field] = source[field]
            gaps[pop][key] = dict(**interval, **spread)
    differences = {}
    for first, second in zip(POPULATIONS, POPULATIONS[1:]):
        pair = partial(_metric_difference, first=first, second=second)
        interval = h2._bootstrap(ctx, pair(grae))
        spread = h2._spread(ctx, grae, pair)
        differences[f"{first}_minus_{second}"] = dict(
            **{key: interval[key] for key in ("diff", "lo", "hi", "n_blocks")},
            by_fold=spread["by_fold"], by_seed_index=spread["by_seed_index"],
            fold_range=[min(spread["by_fold"].values()), max(spread["by_fold"].values())])
    return scores, gaps, differences


def _csv(scores, gaps, differences):
    rows = []
    for arm, populations in scores.items():
        for pop, readouts in populations.items():
            for readout, value in readouts.items():
                rows.append(dict(arm=arm, population=pop, measure=readout, estimate_deg=value))
    intervals = [(pop, key, gap) for pop, estimates in gaps.items() for key, gap in estimates.items()]
    intervals.extend((contrast, "paired_G_M_difference", result)
                     for contrast, result in differences.items())
    for pop, measure, gap in intervals:
        low, high = gap["fold_range"]
        rows.append(dict(arm="grae", population=pop, measure=measure, estimate_deg=gap["diff"],
                         lo_deg=gap["lo"], hi_deg=gap["hi"], fold_min_deg=low, fold_max_deg=high))
    return pd.DataFrame(rows).assign(status=STATUS)


def main() -> None:
    """Score natural-coverage fits and export exploratory paired estimates in degrees."""
    start = perf_counter()
    ctx = common.setup(common.parse_args(__doc__))
    h5_path = ctx.out / "h5_symmetry.json"
    archive_path = ctx.out / "h2_predictions.npz"
    h5 = json.loads(h5_path.read_text(encoding="utf-8"))
    expected_seeds = {str(k): [common.seed_for(ctx, k, s) for s in ctx.seeds] for k in ctx.fold_ids}
    if h5["provenance"]["seeds"] != expected_seeds:
        raise ValueError("H5 must contain the same folds and seeds as the control")
    with np.load(archive_path, allow_pickle=False) as archive:
        records = _collect(ctx, archive)
    scores, gaps, differences = _summarize(ctx, records, h5)
    _csv(scores, gaps, differences).to_csv(ctx.out / f"{STEM}.csv", index=False)
    source_digests = {}
    for path in (h5_path, archive_path):
        with path.open("rb") as stream:
            source_digests[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    elapsed = perf_counter() - start
    common.save_json(ctx, STEM, dict(
        status=STATUS, coverage="natural", error_unit="degrees",
        tuning=f"Per-unit H5 occupancy means in {H5_BINS} angular bins on all guarded training "
               "windows, periodically interpolated at each observed angle",
        reference_sources=dict(G_M="h5_symmetry.json (natural coverage, real and surrogate)",
                               G_O_and_paired_windows="h2_predictions.npz", sha256=source_digests),
        phate_settings=ctx.cfg["phate"], training_steps=ctx.cfg["model"]["steps"],
        ci=ctx.cfg["stats"]["ci"], block_s=ctx.cfg["stats"]["block_s"],
        n_boot=ctx.cfg["stats"]["n_boot"], n_test_windows=sum(len(ctx.folds[k].test_idx)
                                                              for k in ctx.fold_ids),
        sb_mae_deg=scores, grae_gaps_deg=gaps, paired_G_M_differences_deg=differences,
        runtime_seconds=elapsed))
    print(f"{STATUS}. {len(ctx.fold_ids)} folds, {len(ctx.seeds)} seeds, {elapsed:.2f} s.")


if __name__ == "__main__":
    main()
