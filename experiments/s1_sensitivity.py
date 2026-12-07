"""Single-fold sensitivity of the head-direction readouts to scaling and loss weights."""

from copy import deepcopy
from dataclasses import replace
from itertools import groupby
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments import common
from experiments.h2_models_by_readouts import ARMS, READOUTS, _bootstrap, _gaps
from tgml.metrics import sector_balanced_mae
from tgml.models import encode
from tgml.stats import sb_mae_from_errors


GAPS = ("G_I", "G_O", "G_M")
ARM_LABELS = {"ae": "AE", "grae": "GRAE", "sup": "Sup. AE", "hybrid": "Hybrid"}


def _conditions(ctx):
    conditions = {}
    for name in ("main", "zscore"):
        cfg = deepcopy(ctx.cfg)
        if name == "zscore":
            cfg["preprocess"]["mode"] = "zscore"
        conditions[name] = replace(ctx, cfg=cfg), ARMS

    for parameter, arms in (("lam_g", ("grae", "hybrid")), ("lam_s", ("sup", "hybrid"))):
        registered = ctx.cfg["model"]["arms"][arms[0]][parameter]
        for value in ctx.cfg["model"]["sensitivity_lambdas"]:
            if value == registered:
                continue
            cfg = deepcopy(ctx.cfg)
            for arm in arms:
                cfg["model"]["arms"][arm][parameter] = value
            conditions[f"{parameter}={value}"] = replace(ctx, cfg=cfg), arms
    return conditions


def _collect(ctx, conditions):
    k = ctx.cfg["sensitivity"]["fold"]
    fold = ctx.folds[k]
    arrays = dict(test_idx=fold.test_idx, theta=ctx.session.theta[fold.test_idx],
                  t=ctx.session.t[fold.test_idx])
    stores = {name: [] for name in conditions}
    for s in ctx.seeds:
        seed = common.seed_for(ctx, k, s)
        prepared = {}
        for name, (variant, arms) in conditions.items():
            start = len(ctx.fit_times)
            mode = variant.cfg["preprocess"]["mode"]
            # A loss weight cannot change the training draw, input or PHATE reference.
            if mode not in prepared:
                data = common.prepare(variant, fold, "natural", seed)
                prepared[mode] = data, common.fit_reference(variant, data, seed)
            data, y_ref = prepared[mode]
            arrays[f"s{seed}_train_idx"] = data.train_idx
            labeled = np.ones(len(data.train_idx), dtype=bool)
            fits = common.fit_arms(variant, data, list(arms), labeled, seed, y_ref=y_ref)
            for timing in ctx.fit_times[start:]:
                timing["condition"] = name
            for arm, fit in fits.items():
                scores = common.score_code(
                    variant, encode(fit, data.X_train), encode(fit, data.X_test),
                    data.theta_train, labeled, trained=fit,
                )
                radial_cv = scores.pop("_radial_cv")
                for readout, pred in scores.items():
                    stores[name].append(dict(model=arm, readout=readout, pred=pred,
                                             seed=seed, fold=k, theta=data.theta_test,
                                             t=data.t_test, radial_cv=radial_cv))
                    arrays[f"{name}_{arm}_{readout}_s{seed}"] = pred
    return stores, arrays


def _summarize(ctx, stores):
    rows, gaps = [], {}
    n_sectors = ctx.cfg["splits"]["n_sectors"]
    margin = ctx.cfg["stats"]["margin_deg"]
    for name, store in stores.items():
        arms = {r["model"] for r in store}
        if "grae" in arms:
            comparator = name if "sup" in arms else "main"
            gap_store = store if comparator == name else [
                *store, *(r for r in stores["main"] if r["model"] == "sup" and r["readout"] == "knn")
            ]
            gaps[name] = _gaps(ctx, gap_store, "grae")
            gaps[name]["G_I"]["comparator_condition"] = comparator

        # Give the two copies of each arm distinct model keys for paired_pooled.
        paired = ([dict(r, model="main_" + r["model"]) for r in stores["main"]] + store
                  if name != "main" else [])
        for arm, readout in dict.fromkeys((r["model"], r["readout"]) for r in store):
            key = arm, readout
            err, theta, _ = common.pooled_errors(store, *key)
            matching = [r for r in store if (r["model"], r["readout"]) == key]
            seed_scores = [sector_balanced_mae(r["pred"], r["theta"], n_sectors)
                           for r in matching]
            row = dict(condition=name, arm=arm, readout=readout,
                       mae_deg=sb_mae_from_errors(err, theta, n_sectors=n_sectors),
                       seed_min_deg=min(seed_scores), seed_max_deg=max(seed_scores),
                       delta_deg=None, delta_lo_deg=None, delta_hi_deg=None,
                       delta_seed_min_deg=None, delta_seed_max_deg=None)
            if paired:
                baseline = "main_" + arm, readout
                delta = _bootstrap(ctx, common.paired_pooled(paired, key, baseline))
                spread = common.contrast_spread(paired, key, baseline, margins=(-margin, margin))
                row.update(delta_deg=delta["diff"], delta_lo_deg=delta["lo"],
                           delta_hi_deg=delta["hi"], delta_seed_min_deg=min(spread["by_seed"].values()),
                           delta_seed_max_deg=max(spread["by_seed"].values()))
            rows.append(row)
    return rows, gaps


def _condition_label(name):
    if "=" in name:
        parameter, value = name.split("=")
        return rf"$\lambda_{parameter[-1]}={value}$"
    return {"main": "Registered", "zscore": "Z-scored inputs"}[name]


def _interval(value, low, high, digits=1):
    return rf"{value:z.{digits}f} \mbox{{[{low:z.{digits}f}, {high:z.{digits}f}]}}"


def _write_tables(ctx, rows, gaps):
    gap_rows = []
    for condition, group in gaps.items():
        for key in GAPS:
            g = group[key]
            gap_rows.append(dict(kind="gap", condition=condition, arm="grae", gap=key,
                                 comparator_condition=g.get("comparator_condition", condition),
                                 gap_deg=g["diff"], gap_lo_deg=g["lo"], gap_hi_deg=g["hi"],
                                 seed_min_deg=min(g["by_seed"].values()),
                                 seed_max_deg=max(g["by_seed"].values()),
                                 classification=g["classification"]))
    frame = pd.DataFrame([*(dict(kind="score", **r) for r in rows), *gap_rows])
    frame.to_csv(ctx.out / "s1_sensitivity.csv", index=False)

    ci = rf'{ctx.cfg["stats"]["ci"]:.0%}'.replace("%", r"\%")
    lines = [r"\begingroup\fontsize{8}{9}\selectfont\setlength{\tabcolsep}{2pt}",
             r"\begin{tabular}{@{}l@{}}",
             rf"Fold {ctx.cfg['sensitivity']['fold']}, natural occupancy. "
             r"Sector-balanced circular MAE in degrees. \\",
             rf"MAE [seed min, max] above paired difference from registered [{ci} CI]. \\",
             # A long signed interval can wrap below its estimate in full mode.
             r"\begin{tabular}{@{}l*{5}{p{68pt}}@{}}\toprule",
             r"Encoder & Rigid & Monotone & kNN & Affine & Head \\"]

    for name, group in groupby(rows, key=lambda r: r["condition"]):
        lines.append(r"\midrule\multicolumn{6}{@{}l}{\textbf{" + _condition_label(name) + r"}} \\")
        for arm, entries in groupby(group, key=lambda r: r["arm"]):
            by_readout = {r["readout"]: r for r in entries}
            scores, contrasts = [ARM_LABELS[arm]], [""]
            for readout in READOUTS:
                r = by_readout.get(readout)
                scores.append(_interval(r["mae_deg"], r["seed_min_deg"], r["seed_max_deg"])
                              if r else "--")
                if name != "main":
                    contrasts.append(_interval(r["delta_deg"], r["delta_lo_deg"], r["delta_hi_deg"])
                                     if r else "")
            lines.append(" & ".join(scores) + r" \\")
            if name != "main":
                lines.append(" & ".join(contrasts) + r" \\[1pt]")
    lines.extend([r"\bottomrule\end{tabular} \\[4pt]",
                  rf"GRAE gaps in degrees [{ci} CI] and classification. \\",
                  r"\begin{tabular}{@{}lrrr@{}}\toprule",
                  r"Condition & $G_I$ & $G_O$ & $G_M$ \\\midrule"])
    for name, group in gaps.items():
        cells, labels = [_condition_label(name)], [""]
        for key in GAPS:
            g = group[key]
            cells.append(_interval(g["diff"], g["lo"], g["hi"], digits=2))
            labels.append(g["classification"])
        lines.extend([" & ".join(cells) + r" \\", " & ".join(labels) + r" \\"])
    lines.extend([r"\bottomrule\end{tabular}", r"\end{tabular}\endgroup", ""])
    (ctx.out / "s1_sensitivity.tex").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Write scores, paired sensitivity intervals and per-window predictions."""
    start = perf_counter()
    ctx = common.setup(common.parse_args(__doc__))
    k = ctx.cfg["sensitivity"]["fold"]
    if k not in ctx.fold_ids:
        raise ValueError(f"The registered sensitivity fold {k} must be included in --folds.")
    ctx = replace(ctx, fold_ids=[k])
    conditions = _conditions(ctx)
    stores, arrays = _collect(ctx, conditions)
    with threadpool_limits(limits=1):
        rows, gaps = _summarize(ctx, stores)
    _write_tables(ctx, rows, gaps)
    common.save_predictions(ctx, "s1_predictions", **arrays)
    diagnostics = [dict(condition=name, arm=r["model"], seed=r["seed"], radial_cv=r["radial_cv"])
                   for name, store in stores.items() for r in store if r["readout"] == "rigid"]
    common.save_json(ctx, "s1_sensitivity", dict(
        fold=k, coverage="natural", n_train=ctx.cfg["splits"]["n_train"],
        n_labels=ctx.cfg["splits"]["n_train"], model_steps=ctx.cfg["model"]["steps"],
        phate=ctx.cfg["phate"], stats=ctx.cfg["stats"], rows=rows, gaps=gaps,
        diagnostics=diagnostics,
        conditions={name: dict(preprocess=variant.cfg["preprocess"],
                               arms={arm: variant.cfg["model"]["arms"][arm] for arm in arms})
                    for name, (variant, arms) in conditions.items()},
        notes=["All differences are condition minus main, in degrees.",
               "H2 reports the time-shifted-label control (shifted) on every fold.",
               "Each lambda_g condition uses the registered supervised kNN fit for G_I."],
    ))
    times = [t["seconds"] for t in ctx.fit_times if t["model"] in ARMS]
    print(f"Fold {k}, {len(times)} encoder fits, median {np.median(times):.3f} s per fit, "
          f"{perf_counter() - start:.1f} s total.")


if __name__ == "__main__":
    main()
