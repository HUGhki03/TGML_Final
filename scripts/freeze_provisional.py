"""Report the label-free PHATE, AE and variance-floor calibrations for F1."""

import argparse
from datetime import UTC, datetime
import json
from math import floor
from pathlib import Path
from time import perf_counter

from matplotlib.figure import Figure
import numpy as np
from phate import PHATE

from experiments import common
from tgml.config import project_root
from tgml.models import train_model


def _parse_args() -> argparse.Namespace:
    args = common.parse_args(__doc__)
    # The common CLI has already filled its experiment-specific path defaults.
    # Recover explicit path overrides, even if they equal those defaults.
    parent = Path("smoke") if args.smoke else Path()
    paths = argparse.ArgumentParser(add_help=False)
    for option, tree in (("--out", "results"), ("--figdir", "figures")):
        paths.add_argument(option, type=Path, default=Path(tree) / parent / "calibration")
    destinations, _ = paths.parse_known_args()
    args.out, args.figdir = destinations.out, destinations.figdir
    if args.smoke and any(common._enters_reserved(p, project_root(), "calibration")
                          for p in (args.out, args.figdir)):
        raise ValueError("smoke output would enter the full calibration tree")
    if args.folds is not None:
        raise ValueError("calibration requires every fold for the variance-floor check")
    return args


def _optimal_time(X_train: np.ndarray, params: dict, seed: int) -> int:
    model = PHATE(n_components=params["n_components"], knn=params["knn"],
                  decay=params["decay"], mds_solver=params["mds_solver"],
                  t="auto", random_state=seed, n_jobs=1, verbose=0)
    model.fit_transform(X_train)
    return int(model.optimal_t)


def _summarize_times(times: list[int]) -> dict:
    median = float(np.median(times))
    return {"per_seed": times, "median": median, "frozen": floor(median + 0.5)}


def _ae_curve(X_train: np.ndarray, X_val: np.ndarray, params: dict,
              seed: int) -> list[tuple[int, float]]:
    trained = train_model(
        X_train, name="ae", steps=params["steps"], seed=seed, lr=params["lr"],
        r_min=params["r_min"], lam_g=0.0, lam_s=0.0, theta=None, labeled=None,
        y_ref=None, X_val=X_val, eval_every=50,
    )
    return trained.val_recon_curve


def _summarize_steps(curves: list[list[tuple[int, float]]]) -> dict:
    checkpoints = [step for step, _ in curves[0]]
    if not checkpoints or any([step for step, _ in curve] != checkpoints for curve in curves):
        raise ValueError("every seed must have the same nonempty validation checkpoints")
    values = np.array([[mse for _, mse in curve] for curve in curves])
    if not np.isfinite(values).all():
        raise ValueError("nonfinite validation reconstruction error")
    means = values.mean(axis=0)
    best = int(means.argmin())  # train_model logs checkpoints in increasing order.
    return {
        "checkpoints": checkpoints, "per_seed_curves": values.tolist(),
        "mean_curve": means.tolist(), "frozen": checkpoints[best],
        "min_mse": float(means[best]), "hit_upper_bound": best == len(means) - 1,
    }


def _calibrate(ctx: common.Context) -> dict:
    units = np.flatnonzero(ctx.session.unit_group == "adn")
    threshold = ctx.cfg["preprocess"]["zscore_var_floor"]
    min_var, where = float("inf"), {}
    n_pairs = n_below = 0
    times, curves = [], []
    for k, fold in enumerate(ctx.folds):
        for s in ctx.seeds:
            seed = common.seed_for(ctx, k, s)
            data = common.prepare(ctx, fold, "natural", seed)
            # Raw counts keep the floor diagnostic valid even in z-score mode.
            counts = ctx.session.counts[np.ix_(data.train_idx, units)]
            variances = np.sqrt(counts, dtype=np.float64).var(axis=0)
            n_pairs += variances.size
            n_below += int(np.count_nonzero(variances < threshold))
            unit = int(variances.argmin())
            if variances[unit] < min_var:
                min_var = float(variances[unit])
                where = dict(unit_column=int(units[unit]), fold=k, seed_index=s, seed=seed)
            if k == 0:
                times.append(_optimal_time(data.X_train, ctx.cfg["phate"], seed))
            elif k == 1:
                # Search over the calibration range, not the frozen model.steps.
                search = dict(ctx.cfg["model"], steps=ctx.cfg["calibration"]["max_steps"])
                curves.append(_ae_curve(data.X_train, data.X_val, search, seed))
    return {
        "phate_t": _summarize_times(times),
        "steps": _summarize_steps(curves),
        "zscore_floor": {"min_var": min_var, "where": where, "n_below_floor": n_below,
                         "n_pairs": n_pairs, "floor": threshold},
    }


def _plot(ctx: common.Context, steps: dict) -> None:
    fig = Figure(figsize=(7.2, 4))
    ax = fig.subplots()
    x = steps["checkpoints"]
    for i, curve in enumerate(steps["per_seed_curves"]):
        ax.plot(x, curve, color="0.62", lw=1.1, label="Individual seeds" if i == 0 else None)
    ax.plot(x, steps["mean_curve"], color="#0072B2", lw=2, label="Seed mean")
    ax.axvline(steps["frozen"], color="#D55E00", ls="--", lw=1.5,
               label=f"Selected step ({steps['frozen']})")
    ax.set(xlabel="Training step (Adam updates)",
           ylabel="Validation reconstruction MSE (spikes/window)")
    ax.legend(frameon=False)
    common.savefig(fig, ctx, "ae_val_curve")


def main() -> None:
    """Run the calibration and write both figure formats and its JSON record."""
    start = perf_counter()
    ctx = common.setup(_parse_args())
    result = _calibrate(ctx)
    _plot(ctx, result["steps"])
    result["provenance"] = {
        "config_path": str(ctx.config_path), "timestamp": datetime.now(UTC).isoformat(),
        "seconds": perf_counter() - start, "smoke": ctx.smoke,
        "nwb_sha256": ctx.cfg["data"]["sha256"], "model_steps": ctx.cfg["model"]["steps"],
        "calibration_max_steps": ctx.cfg["calibration"]["max_steps"],
        "seeds_by_fold": {k: [common.seed_for(ctx, k, s) for s in ctx.seeds]
                          for k in range(len(ctx.folds))},
    }
    path = ctx.out / "freeze.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{path} ({result['provenance']['seconds']:.2f} s)")


if __name__ == "__main__":
    main()
