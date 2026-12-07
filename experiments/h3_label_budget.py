"""H3 label-budget curves and the paired C3 contrast on held-out wake windows."""

from collections import defaultdict
import fcntl
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

# The brief's direct-script entry point must also work in a fresh checkout.
if __package__ in (None, ""):
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from experiments import common
from tgml.config import load_config
from tgml.decoders import BayesDecoder, RidgeDecoder
from tgml.metrics import circ_err_deg
from tgml.models import encode
from tgml.splits import label_mask, sector_of
from tgml.stats import (
    classify_gap, holm, paired_block_bootstrap, sb_mae_from_errors, two_level_bootstrap,
)


# The singled-out budget is the predeclared C3 endpoint.
C3_BUDGET = 12
SUP = ("sup", "head")
HYBRID = ("hybrid", "head")
METHODS = {
    SUP: ("Supervised AE (head)", "#0072B2", "o"),
    HYBRID: ("Hybrid (head)", "#D55E00", "s"),
    ("grae", "knn"): ("GRAE (kNN)", "#009E73", "^"),
    ("grae", "rigid"): ("GRAE (rigid)", "#CC79A7", "v"),
    ("ridge", "direct"): ("Ridge", "#8C6400", "D"),
    ("bayes", "direct"): ("Bayes", "#444444", "P"),
}


def _fit_decoder(ctx, data, mask, counts, seed, draw, name, timing_only=False):
    options = ctx.cfg["decoders"]
    if name == "ridge":
        decoder = RidgeDecoder(options["ridge_alpha"])
    else:
        decoder = BayesDecoder(options["tuning_harmonics_max"], options["poisson_alpha"],
                               options["n_angle_bins"])
    x, theta = counts[data.train_idx[mask]], data.theta_train[mask]
    start = perf_counter()
    decoder.fit(x, theta)
    ctx.fit_times.append(dict(fold=data.fold, coverage=data.design, seed=seed,
                              model=name, n_labels=len(x), draw=draw,
                              seconds=perf_counter() - start, timing_only=timing_only))
    return decoder


def _draw_mask(data, seed, budget, draw):
    label_seed = int(np.random.SeedSequence([seed, budget, draw]).generate_state(1)[0])
    return label_mask(len(data.train_idx), budget, label_seed)


def _collect(ctx, fold, seed, counts, stores, archive, diagnostics, timing_budgets):
    data = common.prepare(ctx, ctx.folds[fold], "natural", seed)
    reference = common.fit_reference(ctx, data, seed)
    unlabeled = np.zeros(len(data.train_idx), dtype=bool)
    grae = common.fit_arms(ctx, data, ["grae"], unlabeled, seed, y_ref=reference)["grae"]
    grae_codes = encode(grae, data.X_train), encode(grae, data.X_test)
    prefix = f"f{fold}_s{seed}"
    archive.update({f"f{fold}_theta": data.theta_test, f"f{fold}_t": data.t_test,
                    f"f{fold}_test_idx": data.test_idx, f"{prefix}_train_idx": data.train_idx,
                    f"{prefix}_train_theta": data.theta_train})

    schedule = ctx.cfg["label_budget"]
    n_sectors = ctx.cfg["splits"]["n_sectors"]
    test_sectors = sector_of(data.theta_test, n_sectors)
    for budget in schedule["n_labels"]:
        draws = schedule["redraws_at_12"] if budget == C3_BUDGET else 1
        for draw in range(draws):
            mask = _draw_mask(data, seed, budget, draw)
            tag = f"{prefix}_n{budget}_d{draw}"
            archive[f"{tag}_labeled"] = mask
            labeled_sectors = np.unique(sector_of(data.theta_train[mask], n_sectors))
            covered = np.isin(test_sectors, labeled_sectors)
            first_fit = len(ctx.fit_times)
            fits = common.fit_arms(ctx, data, ["sup", "hybrid"], mask, seed, y_ref=reference)
            for entry in ctx.fit_times[first_fit:]:
                entry["draw"] = draw
            codes = {"grae": grae_codes}
            codes.update({name: (encode(tr, data.X_train), encode(tr, data.X_test))
                          for name, tr in fits.items()})
            predictions = {}
            for name, (train, test) in codes.items():
                names = ["knn", "rigid"] if name == "grae" else ["head"]
                scores = common.score_code(ctx, train, test, data.theta_train, mask,
                                           names, trained=fits.get(name))
                diagnostics.append(dict(fold=fold, seed=seed, n_labels=budget, draw=draw,
                                        model=name, radial_cv=scores["_radial_cv"]))
                predictions.update({(name, ro): scores[ro] for ro in names})
            for name in ("ridge", "bayes"):
                decoder = _fit_decoder(ctx, data, mask, counts, seed, draw, name)
                predictions[name, "direct"] = decoder.predict(counts[data.test_idx])
            for (name, ro), pred in predictions.items():
                archive[f"{tag}_{name}_{ro}"] = pred
                stores[budget][draw].append(dict(model=name, readout=ro, fold=fold,
                                                 seed=seed, pred=pred, theta=data.theta_test,
                                                 t=data.t_test, covered=covered))

    # Measure budgets absent from the smoke curve once on the same training data.
    for budget in timing_budgets:
        mask = _draw_mask(data, seed, budget, 0)
        _fit_decoder(ctx, data, mask, counts, seed, 0, "bayes", timing_only=True)


def _bayes_timing(fits, full_cfg):
    schedule = full_cfg["label_budget"]
    n_fold_seed = full_cfg["splits"]["n_blocks"] * full_cfg["seeds"]["n_seeds"]
    by_budget = []
    for budget in schedule["n_labels"]:
        entries = [r for r in fits if r["model"] == "bayes" and r["n_labels"] == budget]
        seconds = [r["seconds"] for r in entries]
        draws = schedule["redraws_at_12"] if budget == C3_BUDGET else 1
        by_budget.append(dict(n_labels=budget, fit_seconds=seconds,
                              timing_only=all(r["timing_only"] for r in entries),
                              mean_fit_seconds=float(np.mean(seconds)), full_fits=n_fold_seed * draws))
    return dict(by_budget=by_budget, projected_full_seconds=sum(
        e["mean_fit_seconds"] * e["full_fits"] for e in by_budget))


def _sector_scores(draws, method, n_sectors):
    # Label coverage belongs to this fold, seed and draw. Pool within each
    # stratum before giving equal weight to its occupied angular sectors.
    rows = [r for store in draws for r in store if (r["model"], r["readout"]) == method]
    covered = np.concatenate([r["covered"] for r in rows])
    theta = np.concatenate([r["theta"] for r in rows])
    errors = np.concatenate([circ_err_deg(r["pred"], r["theta"]) for r in rows])
    return {f"{name}_sector_mae_deg":
            sb_mae_from_errors(errors[mask], theta[mask], n_sectors=n_sectors)
            if mask.any() else None
            for name, mask in (("labeled", covered), ("unlabeled", ~covered))}


def _interval(a, b, theta, t, options):
    if len(a) == 1:
        result = paired_block_bootstrap(a[0], b[0], theta, t, **options)
    else:
        result = two_level_bootstrap(a, b, theta, t, **options)
    return {k: v for k, v in result.items() if k != "boot"}


def _draw_averaged_heads(draws):
    """Represent each window's mean absolute circular error for contrast_spread."""
    if len(draws) == 1:
        return draws[0]
    groups = defaultdict(list)
    for store in draws:
        for row in store:
            if (row["model"], row["readout"]) in (SUP, HYBRID):
                groups[row["fold"], row["seed"], row["model"]].append(row)

    averaged = []
    for (fold, seed, model), rows in groups.items():
        if len(rows) != len(draws):
            raise ValueError("each label draw must contain the same fold/seed pairs")
        order = np.argsort(rows[0]["t"])
        t, theta = rows[0]["t"][order], rows[0]["theta"][order]
        errors = []
        for row in rows:
            order = np.argsort(row["t"])
            if not (np.array_equal(row["t"][order], t)
                    and np.array_equal(row["theta"][order], theta)):
                raise ValueError("test windows or angles differ between label draws")
            errors.append(circ_err_deg(row["pred"][order], theta))
        # contrast_spread takes angles. A positive offset reconstructs the
        # mean absolute error in [0, 180] regardless of the residuals' signs.
        pred = theta + np.deg2rad(np.mean(errors, axis=0))
        averaged.append(dict(fold=fold, seed=seed, model=model, readout="head",
                             theta=theta, t=t, pred=pred))
    return averaged


def _summarize(ctx, stores):
    stats = ctx.cfg["stats"]
    options = dict(block_s=stats["block_s"], n_boot=stats["n_boot"],
                   seed=ctx.cfg["seeds"]["base"], margin=stats["margin_deg"], ci=stats["ci"])
    rows, contrasts, c3 = [], [], None
    margin = stats["margin_deg"]
    for budget in sorted(stores):
        draws = [stores[budget][i] for i in sorted(stores[budget])]
        # In C3 a positive difference is an improvement from adding geometry.
        pairs = [common.paired_pooled(store, SUP, HYBRID) for store in draws]
        theta, t = pairs[0][2:]
        for _, _, truth, times in pairs[1:]:
            if not (np.array_equal(theta, truth) and np.array_equal(t, times)):
                raise ValueError("label draws must have identical test windows and angles")
        head_errors = {method: np.stack([pair[i] for pair in pairs])
                       for i, method in enumerate((SUP, HYBRID))}
        contrast = _interval(head_errors[SUP], head_errors[HYBRID], theta, t, options)
        heads = _draw_averaged_heads(draws)
        spread = common.contrast_spread(heads, SUP, HYBRID, margins=(-margin, margin))
        contrasts.append(dict(n_labels=budget, **contrast, **spread))
        if budget == C3_BUDGET:
            c3_spread = common.contrast_spread(heads, SUP, HYBRID, margins=(margin,))
            c3 = dict(n_labels=budget, **contrast, **c3_spread)
        for method in METHODS:
            if method in head_errors:
                errors = head_errors[method]
            else:
                values = []
                for store in draws:
                    err, truth, times = common.pooled_errors(store, *method)
                    if not (np.array_equal(theta, truth) and np.array_equal(t, times)):
                        raise ValueError(f"{method} has different test windows or angles")
                    values.append(err)
                errors = np.stack(values)
            # Against zero error, the paired interval is the absolute MAE interval.
            score = _interval(errors, np.zeros_like(errors), theta, t, options)
            row = dict(n_labels=budget, model=method[0], readout=method[1],
                       n_draws=len(draws), n_test=len(t), sb_mae_deg=score["diff"],
                       lo_deg=score["lo"], hi_deg=score["hi"])
            row["head_diff_fold_min_deg"], row["head_diff_fold_max_deg"] = spread["fold_range"]
            if budget == C3_BUDGET:
                row.update(_sector_scores(draws, method, ctx.cfg["splits"]["n_sectors"]))
            rows.append(row)
    return rows, contrasts, c3


def _figure(ctx, table):
    fig = Figure(figsize=(6.6, 3.8), layout="constrained")
    ax = fig.subplots()
    for (model, ro), (label, color, marker) in METHODS.items():
        rows = table[(table.model == model) & (table.readout == ro)]
        ax.fill_between(rows.n_labels, rows.lo_deg, rows.hi_deg, color=color, alpha=0.12)
        ax.plot(rows.n_labels, rows.sb_mae_deg, marker=marker, color=color, label=label)
    ax.axhline(90, color="0.4", linestyle="--", linewidth=1, label="Chance (90°)")
    budgets = sorted(table.n_labels.unique())
    ax.set_xscale("log")
    ax.set_xticks(budgets, labels=[str(n) for n in budgets])
    ax.minorticks_off()
    ax.set(xlabel="Labeled training windows", ylabel="Sector-balanced circular MAE (°)",
           ylim=(0, None))
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    common.savefig(fig, ctx, "fig3_label_budget")


def _atomic_json(path, payload):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        tmp.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    Path(tmp.name).replace(path)


def _merge_c3(out, p):
    # Lock the stable directory inode across read/modify/replace.
    directory = os.open(out, os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        path = out / "contrasts.json"
        raw = json.loads(path.read_text()) if path.exists() else {}
        raw["C3"] = p
        _atomic_json(path, raw)
        family = ["C1", "C2", "C3", "C4"]
        if all(k in raw for k in family):
            _atomic_json(out / "contrasts_holm.json",
                         dict(zip(family, holm([raw[k] for k in family]))))
    finally:
        os.close(directory)


def _inside_margin(lo, hi, margin):
    return (classify_gap(lo, hi, margin) == "closed"
            and classify_gap(-hi, -lo, margin) == "closed")


def _self_check():
    # A mathematical tie can land a few ulps inside either limit after wrapping.
    tied = 4.999999999999994
    assert not _inside_margin(tied, tied, 5.0)
    assert not _inside_margin(-tied, -tied, 5.0)
    assert _inside_margin(0., 0., 5.0)


def main() -> None:
    """Run H3 and save paired test predictions (radians), times (s) and errors (°)."""
    ctx = common.setup(common.parse_args(__doc__))
    _self_check()
    stores = defaultdict(lambda: defaultdict(list))
    archive, diagnostics = {}, []
    counts = ctx.session.counts[:, ctx.session.unit_group == "adn"]
    full_cfg = load_config(ctx.config_path)
    timing_budgets = sorted(set(full_cfg["label_budget"]["n_labels"])
                            - set(ctx.cfg["label_budget"]["n_labels"]))
    for fold in ctx.fold_ids:
        for s in ctx.seeds:
            _collect(ctx, fold, common.seed_for(ctx, fold, s), counts, stores, archive,
                     diagnostics, timing_budgets)
            timing_budgets = []
    timing = _bayes_timing(ctx.fit_times, full_cfg)
    rows, contrasts, c3 = _summarize(ctx, stores)
    if c3 is None:
        raise ValueError("H3 requires the 12-label C3 budget")
    margin = ctx.cfg["stats"]["margin_deg"]
    first_inside = next((i for i, c in enumerate(contrasts)
                         if _inside_margin(c["lo"], c["hi"], margin)), None)
    bracket = ([contrasts[first_inside - 1]["n_labels"], contrasts[first_inside]["n_labels"]]
               if first_inside is not None and first_inside > 0 else None)
    table = pd.DataFrame(rows)
    common.save_table(ctx, "h3_budget", table)
    common.save_predictions(ctx, "h3_predictions", **archive)
    common.save_json(ctx, "h3_budget", dict(
        scores=rows, contrast_direction="sup(head) minus hybrid(head), degrees",
        head_differences=contrasts, C3=c3, radial_cv=diagnostics, bayes_timing=timing,
        first_budget_inside_margin=contrasts[first_inside]["n_labels"]
        if first_inside is not None else None, adjacent_budget_bracket=bracket))
    _figure(ctx, table)
    _merge_c3(ctx.out, c3["p_above_margin"])
    print(table.to_string(index=False))
    print(f"C3 = {c3['diff']:.2f}° [{c3['lo']:.2f}, {c3['hi']:.2f}], "
          f"raw p = {c3['p_above_margin']:.4g}, unstable = {c3['unstable']}")
    for entry in timing["by_budget"]:
        print(f"Bayes at {entry['n_labels']} labels: {entry['mean_fit_seconds']:.2f} s/fit "
              f"({len(entry['fit_seconds'])} measured, {entry['full_fits']} full-run fits)")
    print(f"Projected serial Bayes fit time: {timing['projected_full_seconds'] / 3600:.2f} h")


if __name__ == "__main__":
    main()
