"""Winding and H1 lifetime ratios for saved H2 codes and natural PHATE references."""

from collections import defaultdict
from pathlib import Path
import sys
from time import perf_counter

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from ripser import ripser

from experiments import common
from tgml.readouts import winding_report
from tgml.topology import maxmin


def _measure(code, theta, n_landmarks, seed):
    """Score all paired angles for winding and a label-free landmark cloud for H1."""
    cloud = np.asarray(code, dtype=float)
    if cloud.ndim != 2 or cloud.shape[1] != 2 or not np.isfinite(cloud).all():
        raise ValueError("expected a finite two-dimensional code")
    indices = maxmin(cloud, n_landmarks, seed)
    diagram = ripser(cloud[indices], maxdim=1)["dgms"][1]
    life = np.sort(diagram[:, 1] - diagram[:, 0])[::-1]
    # Preserve loop_stats' one-loop infinity and undefined no-loop ratio in strict JSON.
    ratio = None if not len(life) else "inf"
    if len(life) >= 2:
        ratio = float(life[0] / life[1])
    winding = winding_report(cloud, theta) if theta is not None else {}
    return dict(n_points=len(cloud), n_landmarks=len(indices), n_loops=len(life),
                lifetime_ratio=ratio, winding=winding.get("winding"),
                ambiguous=winding.get("ambiguous"))


def _summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["coverage"], row["model"]].append(row)
    summary = []
    for (coverage, model), group in groups.items():
        scored = [r for r in group if r["winding"] is not None]
        n_unit = sum(abs(r["winding"]) == 1 and not r["ambiguous"] for r in scored)
        ratios = [float(r["lifetime_ratio"]) for r in group if r["lifetime_ratio"] is not None]
        stats = [None, None, None]
        if ratios:
            stats = [("inf" if np.isinf(x) else float(x))
                     for x in (min(ratios), np.median(ratios), max(ratios))]
        summary.append(dict(coverage=coverage, model=model, n_codes=len(group),
                            n_winding_scored=len(scored), n_unit_winding=n_unit,
                            unit_winding_share=n_unit / len(scored) if scored else None,
                            n_ratio_defined=len(ratios), ratio_min=stats[0],
                            ratio_median=stats[1], ratio_max=stats[2]))
    return summary


def _collect(ctx, archive):
    rows = []
    keys_by_draw = defaultdict(list)
    for key in archive.files:
        if key.endswith("_code"):
            fold, index, coverage, model = key.removesuffix("_code").split("_", maxsplit=3)
            keys_by_draw[int(fold.removeprefix("f")), int(index.removeprefix("s"))].append(
                (coverage, model, key))
    n_landmarks = ctx.cfg["topology"]["n_landmarks"]
    for k in ctx.fold_ids:
        fold = ctx.folds[k]
        theta = archive[f"f{k}_theta"]
        if not (np.array_equal(fold.test_idx, archive[f"f{k}_test_idx"])
                and np.array_equal(theta, ctx.session.theta[fold.test_idx])):
            raise ValueError(f"H2 test rows or angles differ in fold {k}")
        for s in ctx.seeds:
            seed = common.seed_for(ctx, k, s)
            draw = dict(fold=k, seed_index=s, seed=seed)
            saved = keys_by_draw[k, s]
            if not saved:
                raise ValueError(f"H2 archive contains no codes for fold {k}, seed index {s}")
            for coverage, model, key in saved:
                rows.append(dict(**draw, coverage=coverage, model=model, split="test",
                                 **_measure(archive[key], theta, n_landmarks, seed)))
            data = common.prepare(ctx, fold, "natural", seed)
            if not np.array_equal(data.train_idx, archive[f"f{k}_s{s}_natural_train_idx"]):
                raise ValueError(f"PHATE training rows differ from H2 in fold {k}, seed {seed}")
            reference = common.fit_reference(ctx, data, seed)
            rows.append(dict(**draw, coverage="natural", model="phate_reference", split="train",
                             **_measure(reference, None, n_landmarks, seed)))
            print(f"Fold {k}, seed {seed}: {len(saved)} codes and one PHATE reference", flush=True)
    return rows


def main() -> None:
    """Write one CSV row per code and grouped summaries of the dimensionless diagnostics."""
    start = perf_counter()
    ctx = common.setup(common.parse_args(__doc__))
    with np.load(ctx.out / "h2_predictions.npz", allow_pickle=False) as archive:
        rows = _collect(ctx, archive)
    summary = _summarize(rows)
    name = "h2_code_diagnostics"
    pd.DataFrame(rows).merge(pd.DataFrame(summary), on=["coverage", "model"],
                             validate="many_to_one").to_csv(ctx.out / f"{name}.csv", index=False)
    common.save_json(ctx, name, dict(
        rows=rows, summary=summary, n_landmarks_max=ctx.cfg["topology"]["n_landmarks"],
        landmark_method="Seeded maxmin on the 2-D code, no density filter or null, H1 via Ripser.",
        ratio_convention="No loop: null (excluded from summaries). One loop: inf (included).",
        winding_scope="Held-out encoders only. All codes with ambiguous winding count in the denominator.",
        elapsed_s=perf_counter() - start))
    print(f"{len(rows)} rows in {perf_counter() - start:.2f} s")


if __name__ == "__main__":
    main()
