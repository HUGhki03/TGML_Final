"""Supervised kNN benefit before and after appending other thalamic units."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import sys
from time import perf_counter

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from experiments import common
from experiments import h4_titration as h4
from tgml.data import preprocess
from tgml.models import encode
from tgml.stats import sb_mae_from_errors


ARMS = ("grae", "hybrid")
DOSES = ("baseline", "untuned")


def _zscore_context(ctx):
    cfg = deepcopy(ctx.cfg)
    cfg["preprocess"]["mode"] = "zscore"
    return replace(ctx, cfg=cfg)


def _share(x, n_adn):
    variance = x.var(axis=0)
    return float(variance[n_adn:].sum() / variance.sum())


def _collect(ctx):
    """Fit each dose on the same natural draw used by S1 at that fold and seed."""
    stores = {dose: [] for dose in DOSES}
    other = ctx.session.counts[:, ctx.session.unit_group == "other"]
    adn = ctx.session.counts[:, ctx.session.unit_group == "adn"]
    combined = np.column_stack((adn, other))
    variance = []
    for k in ctx.fold_ids:
        for s in ctx.seeds:
            seed = common.seed_for(ctx, k, s)
            baseline = common.prepare(ctx, ctx.folds[k], "natural", seed)
            untuned = common.prepare(ctx, ctx.folds[k], "natural", seed, extra_counts=other)
            if not np.array_equal(baseline.train_idx, untuned.train_idx):
                raise ValueError("Untuned and baseline use different training draws")
            for dose, data in (("baseline", baseline), ("untuned", untuned)):
                labeled = np.ones(len(data.train_idx), dtype=bool)
                start = len(ctx.fit_times)
                fits = common.fit_arms(ctx, data, list(ARMS), labeled, seed)
                for timing in ctx.fit_times[start:]:
                    timing.update(operation=dose, n_train=len(labeled), n_units=data.X_train.shape[1])
                for arm, fit in fits.items():
                    scores = common.score_code(
                        ctx, encode(fit, data.X_train), encode(fit, data.X_test),
                        data.theta_train, labeled, ["knn"],
                    )
                    stores[dose].append(dict(fold=k, seed=seed, model=arm, readout="knn",
                                             pred=scores["knn"], theta=data.theta_test, t=data.t_test))
            # H4 measured variance across all tracked wake windows. Each natural
            # draw supplies its own training-only scales, including the variance floor.
            prep = ctx.cfg["preprocess"]
            scaled = preprocess(combined, untuned.train_idx, prep["mode"], prep["zscore_var_floor"])
            variance.append(dict(fold=k, seed=seed, session_share=_share(scaled, adn.shape[1]),
                                 train_share=_share(untuned.X_train, adn.shape[1])))
    return stores, variance


def _options(ctx):
    stats = ctx.cfg["stats"]
    return dict(block_s=stats["block_s"], n_boot=stats["n_boot"], ci=stats["ci"],
                margin=stats["margin_deg"], seed=ctx.cfg["seeds"]["base"])


def _delta(stores, summaries, options):
    # H4's C4 helper accepts two arbitrary doses. Its four-way window pairing
    # gives B(first) - B(second), including the covariance between doses.
    delta = h4._c4(stores["untuned"], stores["baseline"], options)
    delta["spread"] = h4._c4_spread(summaries["untuned"]["spread"],
                                     summaries["baseline"]["spread"], options["margin"])
    return delta


def _summarize(ctx, stores):
    options = _options(ctx)
    summaries = {}
    for dose in DOSES:
        records = stores[dose]
        result = h4._interval(*h4._benefit(records), options)
        result["spread"] = common.contrast_spread(
            records, ("grae", "knn"), ("hybrid", "knn"), margins=(options["margin"],),
        )
        summaries[dose] = result
    summaries["delta"] = _delta(stores, summaries, options)
    return summaries


def _registered(ctx):
    """Read H4 marginal intervals and recover the paired delta from its archive."""
    meta = json.loads((ctx.out / "h4_titration.json").read_text())
    seeds = {str(k): [common.seed_for(ctx, k, s) for s in ctx.seeds] for k in ctx.fold_ids}
    if seeds != meta["provenance"]["seeds"]:
        raise ValueError("H4 comparison requires matching folds and seeds in h4_titration.json")
    doses = {row["operation"]: row for row in meta["doses"]}
    stores = {dose: [] for dose in DOSES}
    with np.load(ctx.out / "h4_predictions.npz", allow_pickle=False) as archive:
        for k in ctx.fold_ids:
            idx = ctx.folds[k].test_idx
            t, theta = archive[f"f{k}_t"], archive[f"f{k}_theta"]
            if not (np.array_equal(idx, archive[f"f{k}_test_idx"])
                    and np.array_equal(t, ctx.session.t[idx])
                    and np.array_equal(theta, ctx.session.theta[idx])):
                raise ValueError(f"H4 comparison has different test windows in fold {k}")
            for seed in seeds[str(k)]:
                for dose in DOSES:
                    for arm in ARMS:
                        pred = archive[f"f{k}_s{seed}_{dose}_{arm}_knn"]
                        stores[dose].append(dict(fold=k, seed=seed, model=arm, readout="knn",
                                                 pred=pred, theta=theta, t=t))

    summaries = {}
    for dose in DOSES:
        row = doses[dose]
        a, b, theta, _ = h4._benefit(stores[dose])
        estimated = sb_mae_from_errors(a, theta) - sb_mae_from_errors(b, theta)
        if not np.isclose(estimated, row["B_deg"], atol=1e-9, rtol=0):
            raise ValueError(f"Archived {dose} predictions disagree with h4_titration.json")
        summaries[dose] = dict(diff=row["B_deg"], lo=row["B_lo_deg"], hi=row["B_hi_deg"],
                               spread=row["B_spread"])
    summaries["delta"] = _delta(stores, summaries, _options(ctx))
    rho = doses["untuned"]["rho"]
    return summaries, rho / (1 + rho)


def main() -> None:
    """Write paired H4 effects in degrees and the added units' variance shares."""
    start = perf_counter()
    ctx = common.setup(common.parse_args(__doc__))
    registered, sqrt_share = _registered(ctx)
    ctx = _zscore_context(ctx)
    stores, variance = _collect(ctx)
    results = {"zscore": _summarize(ctx, stores), "sqrt_center": registered}
    session_share = {mode: float(value) for mode, value in (
        ("zscore", np.mean([r["session_share"] for r in variance])), ("sqrt_center", sqrt_share))}
    train_share = float(np.mean([r["train_share"] for r in variance]))
    rows = []
    for mode, effects in results.items():
        for name, effect in effects.items():
            spread = effect["spread"]
            rows.append(dict(
                preprocess=mode, contrast=name, estimate_deg=effect["diff"],
                lo_deg=effect["lo"], hi_deg=effect["hi"],
                fold_min_deg=min(spread["by_fold"].values()), fold_max_deg=max(spread["by_fold"].values()),
                seed_min_deg=min(spread["by_seed"].values()), seed_max_deg=max(spread["by_seed"].values()),
                by_fold_deg=json.dumps(spread["by_fold"]), by_seed_rank_deg=json.dumps(spread["by_seed"]),
                untuned_session_variance_share=session_share[mode],
                untuned_training_variance_share=train_share if mode == "zscore" else None,
            ))
    frame = pd.DataFrame(rows)
    frame.to_csv(ctx.out / "h4_untuned_zscore.csv", index=False)
    seconds = perf_counter() - start
    common.save_json(ctx, "h4_untuned_zscore", dict(
        coverage="natural", preprocess=ctx.cfg["preprocess"], stats=ctx.cfg["stats"],
        benefit_deg="GRAE minus hybrid sector-balanced circular kNN MAE",
        delta_deg="Untuned benefit minus baseline benefit",
        training_draws=dict(zscore="S1 natural draws on the guarded folds, paired across doses.",
                            sqrt_center="Archived H4 draws restricted to eligible shifted sources."),
        registered_sources=["h4_titration.json", "h4_predictions.npz"],
        results=results, untuned_session_variance_share=session_share,
        variance_scope="Share of total variance across all tracked wake windows, averaged over draws.",
        zscore_train_variance_share=train_share, zscore_variance_by_draw=variance, elapsed_s=seconds,
    ))
    print(frame[["preprocess", "contrast", "estimate_deg", "lo_deg", "hi_deg"]].to_string(index=False))
    print(f"Other-unit share of z-scored variance: {session_share['zscore']:.4%} of session variance, "
          f"{train_share:.4%} of training variance. Total: {seconds:.2f} s.")


if __name__ == "__main__":
    main()
