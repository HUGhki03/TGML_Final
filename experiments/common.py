"""Shared training, readout and output protocol for H1–H4.

Use ctx.folds[k] for k in ctx.fold_ids. All training masks index the sampled
windows in FitData order. Test predictions are radians, errors are degrees,
and time is in session seconds.
"""

import argparse
from dataclasses import dataclass, field
import hashlib
from importlib.metadata import version
import json
from pathlib import Path, PurePath
import platform
from time import perf_counter

from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from tgml.config import load_config, project_root
from tgml.data import Session, load_session, preprocess
from tgml.decoders import BayesDecoder, RidgeDecoder
from tgml.metrics import circ_err_deg, sector_balanced_mae
from tgml.models import Trained, angle_head, encode, model_specs, train_model
from tgml.readouts import make_ladder
from tgml.reference import embed_out_of_sample, phate_reference
from tgml.splits import Fold, make_folds, sample_training
from tgml.stats import _TIE_TOL, sb_mae_from_errors


def parse_args(description: str) -> argparse.Namespace:
    """Parse the common CLI, resolving output defaults after reading --smoke."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--config", type=Path, default=Path("configs/frozen.yaml"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--figdir", type=Path)
    parser.add_argument("--folds", type=int, nargs="+", metavar="K")
    parser.add_argument("--n-jobs", type=int, default=1)
    args = parser.parse_args()
    mode = "smoke" if args.smoke else "full"
    if args.out is None:
        args.out = Path("results") / mode
    if args.figdir is None:
        args.figdir = Path("figures") / mode
    return args


@dataclass
class Context:
    """Session, all indexed folds, selected fold IDs, and zero-based seed indices."""

    cfg: dict
    session: Session
    out: Path
    figdir: Path
    smoke: bool
    folds: list[Fold]
    fold_ids: list[int]
    seeds: list[int]
    config_path: Path = Path("configs/frozen.yaml")
    n_jobs: int = 1
    fit_times: list[dict] = field(default_factory=list)


def _enters_reserved(directory: Path, root: Path, other: str) -> bool:
    """Return True if directory is results/<other> or figures/<other>, or inside one.

    Spelling cannot decide this on macOS: the default volume is case
    insensitive, firmlinks (/System/Volumes/Data/Users is /Users) and
    /.vol/<dev>/<ino> paths are not resolved away, and results/ or the mode
    directory may be a symlink to other storage. So split each path into its
    deepest existing directory, compared by file identity, and the part that
    does not exist yet, compared case-folded.
    """
    target = directory.resolve()
    for tree in ("results", "figures"):
        reserved = (root / tree / other).resolve()
        base = next(a for a in (reserved, *reserved.parents) if a.exists())
        rest = reserved.relative_to(base).parts
        for ancestor in (target, *target.parents):
            if not (ancestor.exists() and ancestor.samefile(base)):
                continue
            below = target.relative_to(ancestor).parts
            if [x.casefold() for x in below[:len(rest)]] == [x.casefold() for x in rest]:
                return True
    return False


def setup(args: argparse.Namespace) -> Context:
    """Verify the recording, load it once and split the complete wake epoch."""
    root = project_root()
    cfg = load_config(args.config, smoke=args.smoke)
    mode, other = ("smoke", "full") if args.smoke else ("full", "smoke")
    out = Path(args.out or Path("results") / mode)
    figdir = Path(args.figdir or Path("figures") / mode)
    for directory in (out, figdir):
        if _enters_reserved(directory, root, other):
            raise ValueError(f"{mode} output would enter the {other} tree: {directory}")
    # tgml.models builds the network from the default config at import, so a
    # run config with another architecture would be recorded but not trained.
    default_model = load_config()["model"]
    for key in ("hidden", "latent"):
        if cfg["model"][key] != default_model[key]:
            raise ValueError(f"model.{key} differs from configs/frozen.yaml, "
                             "which tgml.models uses to build the network")

    data, splits = cfg["data"], cfg["splits"]
    nwb = root / data["nwb_path"]
    with nwb.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != data["sha256"]:
        raise ValueError(f"NWB sha256 mismatch for {nwb}: expected {data['sha256']}, got {digest}")
    session = load_session(str(nwb), data["bin_s"], data["min_tracking_samples"])
    folds = make_folds(session.t, splits["n_blocks"], splits["guard_s"],
                       session.wake_start, session.wake_stop)
    ids = args.folds if args.folds is not None else cfg.get("folds", range(len(folds)))
    ids = list(ids)
    if len(set(ids)) != len(ids) or any(k not in range(len(folds)) for k in ids):
        raise ValueError(f"folds must be distinct IDs in [0, {len(folds) - 1}]")
    out.mkdir(parents=True, exist_ok=True)
    figdir.mkdir(parents=True, exist_ok=True)
    return Context(cfg, session, out, figdir, args.smoke, folds, ids,
                   list(range(cfg["seeds"]["n_seeds"])), Path(args.config), args.n_jobs)


def seed_for(ctx: Context, fold: int, s: int) -> int:
    """Return the registered random seed for fold and seed index s."""
    return ctx.cfg["seeds"]["base"] + 1000 * fold + s


@dataclass
class FitData:
    """Session indices and arrays aligned to the selected train/val/test rows.

    X_* are (windows, input units) matrices in training coordinates;
    theta_* are (windows,) radians and t_test is (test windows,) seconds.
    """

    train_idx: np.ndarray
    test_idx: np.ndarray
    val_idx: np.ndarray
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    theta_train: np.ndarray
    theta_test: np.ndarray
    t_test: np.ndarray
    fold: int = 0
    design: str = "natural"


def prepare(
    ctx: Context, fold: Fold, design: str, seed: int, placement: int = 0,
    units: np.ndarray | None = None, extra_counts: np.ndarray | None = None,
) -> FitData:
    """Draw one training set and apply its preprocessing to every fold role.

    Parameters
    ----------
    placement : int
        For 13to1, pass seed index s % 4.
    units : (u,) integer indices or boolean mask, optional
        Session columns to include. Defaults to all ADn units.
    extra_counts : (n_wake, k) array, optional
        Additional raw count columns aligned to the complete session.
    """
    session, cfg = ctx.session, ctx.cfg
    train = sample_training(fold.train_idx, session.theta, design,
                            cfg["splits"]["n_train"], seed, placement, cfg)
    counts = session.counts[:, session.unit_group == "adn" if units is None else units]
    if extra_counts is not None:
        extra = np.asarray(extra_counts)
        if extra.ndim != 2 or len(extra) != len(counts):
            raise ValueError("extra_counts must be a matrix aligned to session windows")
        counts = np.column_stack((counts, extra))
    prep = cfg["preprocess"]
    x = preprocess(counts, train, prep["mode"], prep["zscore_var_floor"])
    test, val = fold.test_idx, fold.val_idx
    return FitData(train, test, val, x[train], x[val], x[test], session.theta[train],
                   session.theta[test], session.t[test], fold.k, design)


def _record_fit(ctx: Context, data: FitData, seed: int, name: str, seconds: float,
                **details: int | float) -> None:
    ctx.fit_times.append(dict(fold=data.fold, coverage=data.design, seed=seed,
                              model=name, seconds=seconds, **details))


def fit_reference(ctx: Context, data: FitData, seed: int) -> np.ndarray:
    """Fit and time the label-free (n_train, 2) reference for reuse across fits."""
    start = perf_counter()
    y_ref = phate_reference(data.X_train, seed, ctx.cfg)
    _record_fit(ctx, data, seed, "phate", perf_counter() - start)
    return y_ref


def fit_arms(
    ctx: Context, data: FitData, arms: list[str], labeled: np.ndarray, seed: int,
    steps: int | None = None, y_ref: np.ndarray | None = None,
    sup_weight: np.ndarray | None = None,
) -> dict[str, Trained]:
    """Fit named arms on the same inputs, step count and initialization seed.

    labeled and optional sup_weight have shape (n_train,). y_ref has shape
    (n_train, 2). To weight only the 13:1 supervised comparison, call this
    function separately with arms=["sup"] and its weights.
    """
    cfg = ctx.cfg
    specs = model_specs(cfg)
    if steps is None:
        steps = cfg["model"]["steps"]
    needs_ref = {name for name in arms if specs[name][0] > 0
                 or (name == "hybrid" and specs[name][1] > 0)}
    if needs_ref and y_ref is None:
        y_ref = fit_reference(ctx, data, seed)
    fits = {}
    for name in arms:
        lam_g, lam_s = specs[name]
        tr = train_model(data.X_train, name, steps, seed,
                         y_ref=y_ref if name in needs_ref else None,
                         theta=data.theta_train if lam_s > 0 else None,
                         labeled=labeled if lam_s > 0 else None,
                         sup_weight=sup_weight if lam_s > 0 else None,
                         lr=cfg["model"]["lr"], r_min=cfg["model"]["r_min"],
                         lam_g=lam_g, lam_s=lam_s, X_val=data.X_val)
        fits[name] = tr
        _record_fit(ctx, data, seed, name, tr.seconds, steps=steps,
                    n_labels=int(labeled.sum()) if lam_s > 0 else 0)
    return fits


Scores = dict[str, np.ndarray | float]


def score_code(
    ctx: Context, z_train: np.ndarray, z_test: np.ndarray, theta_train: np.ndarray,
    labeled: np.ndarray, readouts: list[str] | None = None, *, trained: Trained | None = None,
) -> Scores:
    """Score (n, 2) codes, fitting each map to the same labeled training rows.

    Returns
    -------
    dict
        (n_test,) predictions in radians. _radial_cv is the held-out radial
        CV about the training Taubin center. Pass trained to include a
        supervised arm's head by default or request it in readouts.
    """
    ladder = make_ladder(ctx.cfg)
    has_head = trained is not None and trained.lam_s > 0
    names = list(ladder) if readouts is None else readouts
    if readouts is None and has_head:
        names.append("head")
    mask = np.asarray(labeled)
    if mask.dtype != bool or mask.shape != (len(z_train),):
        raise ValueError("labeled must be a boolean mask over training codes")
    lab = z_train[mask], theta_train[mask]
    rigid = ladder["rigid"].fit(z_train, *lab)
    scores = {"_radial_cv": rigid.radial_cv(z_test)}
    for name in names:
        if name == "head":
            if not has_head:
                raise ValueError("head requires a trained arm with a supervised loss")
            scores[name] = angle_head(trained, z_test)
        else:
            model = rigid if name == "rigid" else ladder[name].fit(z_train, *lab)
            scores[name] = model.predict(z_test)
    return scores


def _shifted_labels(
    ctx: Context, data: FitData, labeled: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read θ(t + shift) within each guarded training block on the wake clock.

    Wrap on the block's retained time span, as in a circular-shift control.
    If tracking is absent at the target bin, use the next observed bin in that
    block; such advances can map two sources to one target (fold 0 smoke: 720
    sources, 700 distinct targets), so the label marginal and autocorrelation
    are kept only approximately. Return the labels (radians),
    their additional delay (seconds) and whether the target wrapped, all in
    labeled row order.
    """
    session = ctx.session
    width = ctx.cfg["data"]["bin_s"]
    bins = np.rint((session.t - session.wake_start) / width).astype(int)
    shift = ctx.cfg["nuisance"]["label_shift_s"] / width
    if not np.isclose(shift, round(shift)):
        raise ValueError("the label shift must be a whole number of session bins")
    source = data.train_idx[labeled]
    output = np.empty(len(source))
    delay_s = np.empty(len(source))
    wrapped = np.zeros(len(source), bool)
    eligible = ctx.folds[data.fold].train_idx
    if not np.isin(source, eligible).all():
        raise ValueError("shifted-label sources must be eligible training rows")
    for block in ctx.folds:
        rows = np.intersect1d(eligible, block.test_idx, assume_unique=True)
        selected = np.isin(source, rows)
        if not selected.any():
            continue
        clock = bins[rows]
        span = clock[-1] - clock[0] + 1
        offset = bins[source[selected]] - clock[0] + round(shift)
        wrapped[selected] = offset >= span
        target = clock[0] + offset % span
        shifted = rows[np.searchsorted(clock, target)]
        output[selected] = session.theta[shifted]
        delay_s[selected] = (bins[shifted] - target) * width
    return output, delay_s, wrapped


def baselines(
    ctx: Context, data: FitData, labeled: np.ndarray, seed: int,
    grae_code: tuple[np.ndarray, np.ndarray] | None = None,
    y_ref: np.ndarray | None = None,
) -> dict[str, Scores]:
    """Score PCA/PHATE by the ladder, raw ADn decoders, chance and shift.

    Supply grae_code=(z_train, z_test) from the matching GRAE fit and its
    (n_train, 2) PHATE reference when available. A standalone call fits any
    missing reference/code. Direct count decoders and chance use 'direct';
    the shifted-label GRAE prediction uses 'knn'.
    """
    cfg = ctx.cfg
    start = perf_counter()
    pca = PCA(n_components=cfg["phate"]["n_components"], svd_solver="full")
    z_pca = pca.fit_transform(data.X_train)
    _record_fit(ctx, data, seed, "pca", perf_counter() - start)
    if y_ref is None:
        y_ref = fit_reference(ctx, data, seed)
    out = {}
    for name, train in (("pca", z_pca), ("phate", y_ref)):
        test = embed_out_of_sample(data.X_train, train, data.X_test, cfg["readouts"]["embed_knn"])
        out[name] = score_code(ctx, train, test, data.theta_train, labeled)

    # These decoders always see the original ADn counts, including at H4 doses.
    raw = ctx.session.counts[:, ctx.session.unit_group == "adn"]
    train_counts, test_counts = raw[data.train_idx[labeled]], raw[data.test_idx]
    options = cfg["decoders"]
    decoders = {
        "ridge": RidgeDecoder(options["ridge_alpha"]),
        "bayes": BayesDecoder(options["tuning_harmonics_max"], options["poisson_alpha"],
                              options["n_angle_bins"]),
    }
    for name, decoder in decoders.items():
        start = perf_counter()
        decoder.fit(train_counts, data.theta_train[labeled])
        _record_fit(ctx, data, seed, name, perf_counter() - start, n_labels=len(train_counts))
        out[name] = {"direct": decoder.predict(test_counts)}
    rng = np.random.default_rng(seed)
    out["chance"] = {"direct": rng.uniform(0.0, 2 * np.pi, len(test_counts))}
    if grae_code is None:
        tr = fit_arms(ctx, data, ["grae"], labeled, seed, y_ref=y_ref)["grae"]
        grae_code = encode(tr, data.X_train), encode(tr, data.X_test)
    train, test = grae_code
    if train.shape != (len(data.train_idx), 2) or test.shape != (len(data.test_idx), 2):
        raise ValueError("grae_code must align with both train and test windows")
    start = perf_counter()
    shifted, delay_s, wrapped = _shifted_labels(ctx, data, labeled)
    knn = make_ladder(cfg)["knn"].fit(train, train[labeled], shifted)
    _record_fit(ctx, data, seed, "shifted", perf_counter() - start, n_labels=len(shifted),
                shift_s=cfg["nuisance"]["label_shift_s"],
                n_gap_targets=int(np.count_nonzero(delay_s)), max_extra_s=float(delay_s.max()),
                n_wrapped_targets=int(wrapped.sum()))
    out["shifted"] = {"knn": knn.predict(test)}
    return out


def errors_table(rows: list[dict]) -> pd.DataFrame:
    """Build one row per fit/readout; compute missing scores from pred/theta (rad).

    Rows may carry an existing sb_mae_deg or a pair of (n_test,) arrays.
    Diagnostics that do not apply to a baseline are left empty.
    """
    keys = ["experiment", "fold", "seed", "coverage", "model", "readout", "n_labels", "dose"]
    columns = keys + ["sb_mae_deg", "recon_mse", "radial_cv", "seconds"]
    records = []
    for row in rows:
        record = {key: row[key] for key in keys if key != "dose"}
        record["dose"] = row.get("dose")
        record["sb_mae_deg"] = (row["sb_mae_deg"] if "sb_mae_deg" in row
                                else sector_balanced_mae(row["pred"], row["theta"]))
        for key in ("recon_mse", "radial_cv", "seconds"):
            record[key] = row.get(key)
        records.append(record)
    df = pd.DataFrame.from_records(records, columns=columns)
    if df.duplicated(keys).any():
        raise ValueError("duplicate fit/readout in errors table")
    return df


def pooled_errors(pred_store: list[dict], model: str, readout: str
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pool one condition's predictions into chronological, paired test windows.

    Supply one record per (fold, seed, model, readout), with arrays pred,
    theta (radians) and t (session seconds). Within each fold every seed
    must score exactly the same windows. Returns (mean error in degrees,
    true angle in radians, time in seconds), each of shape (n_windows,).
    """
    by_fold = {}
    expected = {(row["fold"], row["seed"]) for row in pred_store}
    for row in pred_store:
        if row["model"] != model or row["readout"] != readout:
            continue
        t, theta, pred = (np.asarray(row[key]) for key in ("t", "theta", "pred"))
        if (t.ndim != 1 or not len(t) or pred.shape != t.shape or theta.shape != t.shape
                or not all(np.isfinite(v).all() for v in (t, theta, pred))):
            raise ValueError("t, theta and pred must be aligned, finite nonempty vectors")
        order = t.argsort()
        t, theta = t[order], theta[order]
        if np.any(np.diff(t) <= 0):
            raise ValueError("duplicate test timestamp in one seed")
        times, truth, errors = by_fold.setdefault(row["fold"], (t, theta, {}))
        if not np.array_equal(times, t) or not np.array_equal(truth, theta):
            raise ValueError("test windows or true angles differ between seeds")
        if row["seed"] in errors:
            raise ValueError("duplicate seed in one fold")
        errors[row["seed"]] = circ_err_deg(pred[order], theta)
    if not by_fold:
        raise ValueError(f"no predictions for {model}/{readout}")
    seen = {(fold, s) for fold, (_, _, errors) in by_fold.items() for s in errors}
    if missing := expected - seen:
        raise ValueError(f"missing {model}/{readout} predictions for {sorted(missing)}")
    pooled, truth, times = [], [], []
    for t, theta, errors in by_fold.values():
        pooled.append(np.mean([errors[s] for s in sorted(errors)], axis=0))
        truth.append(theta)
        times.append(t)
    t = np.concatenate(times)
    order = t.argsort()
    if np.any(np.diff(t[order]) <= 0):
        raise ValueError("test windows overlap across folds")
    return np.concatenate(pooled)[order], np.concatenate(truth)[order], t[order]


def paired_pooled(pred_store: list[dict], a: tuple[str, str], b: tuple[str, str]
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pool two (model, readout) conditions and check they score the same windows.

    Use this for every paired contrast. Returns (err_a, err_b, theta, t):
    seed-averaged errors in degrees, true angles in radians and times in
    seconds, each (n_windows,), ready for tgml.stats.paired_block_bootstrap.
    """
    err_a, theta_a, t_a = pooled_errors(pred_store, *a)
    err_b, theta_b, t_b = pooled_errors(pred_store, *b)
    if not (np.array_equal(t_a, t_b) and np.array_equal(theta_a, theta_b)):
        raise ValueError(f"{a} and {b} were not scored on the same test windows")

    # Pooling sorts by time, which would hide two conditions whose folds hold
    # each other's windows; compare the windows fold by fold as well.
    def windows(condition: tuple[str, str]) -> dict:
        return {row["fold"]: np.sort(np.asarray(row["t"])) for row in pred_store
                if (row["model"], row["readout"]) == condition}

    by_a, by_b = windows(a), windows(b)
    if by_a.keys() != by_b.keys() or any(not np.array_equal(by_a[k], by_b[k]) for k in by_a):
        raise ValueError(f"{a} and {b} were not scored on the same test windows in each fold")
    return err_a, err_b, theta_a, t_a


def contrast_spread(pred_store: list[dict], a: tuple[str, str], b: tuple[str, str],
                    margins: tuple[float, ...] = (5.0,)) -> dict:
    """Fold and seed spread of SB-MAE(a) - SB-MAE(b), in degrees.

    The proposal reports seed and fold spread beside every interval and calls
    a contrast unstable when folds fall on different sides of its margin.
    by_fold averages seeds per window inside each fold; by_seed pools seed
    index s (its rank among the fold's seeds, since registered seeds differ
    by fold) over folds. unstable is True when two or more folds exist and a
    margin lies within [smallest, largest] fold estimate. Pass margins=(-5, 5)
    for two-sided gaps.
    """
    rows = [r for r in pred_store if (r["model"], r["readout"]) in (a, b)]
    paired_pooled(rows, a, b)  # validates that a and b are paired everywhere

    def estimate(subset: list[dict]) -> float:
        err_a, err_b, theta, _ = paired_pooled(subset, a, b)
        return float(sb_mae_from_errors(err_a, theta) - sb_mae_from_errors(err_b, theta))

    folds = sorted({r["fold"] for r in rows})
    rank = {(k, seed): i for k in folds
            for i, seed in enumerate(sorted({r["seed"] for r in rows if r["fold"] == k}))}
    by_fold = {int(k): estimate([r for r in rows if r["fold"] == k]) for k in folds}
    by_seed = {int(i): estimate([r for r in rows if rank[r["fold"], r["seed"]] == i])
               for i in sorted(set(rank.values()))}
    lo, hi = min(by_fold.values()), max(by_fold.values())
    # Same tie tolerance as classify_gap, so float noise at a margin cannot
    # flip the flag.
    unstable = len(by_fold) > 1 and any(lo - _TIE_TOL <= m <= hi + _TIE_TOL for m in margins)
    return {"by_fold": by_fold, "by_seed": by_seed, "fold_range": [lo, hi],
            "margins": list(margins), "unstable": bool(unstable)}


def _artifact(directory: Path, name: str, extension: str) -> Path:
    if not name or Path(name).name != name:
        raise ValueError("artifact name must be a filename stem")
    return directory / (name + extension)


def save_predictions(ctx: Context, name: str, **arrays: np.ndarray) -> Path:
    """Save named per-window arrays in a compressed, pickle-free NPZ."""
    path = _artifact(ctx.out, name, ".npz")
    if any(np.asarray(a).dtype.hasobject for a in arrays.values()):
        raise ValueError("prediction archives require pickle-free arrays")
    np.savez_compressed(path, **arrays)
    return path


def save_table(ctx: Context, name: str, df: pd.DataFrame,
               latex_columns: list[str] | None = None) -> None:
    """Write the full CSV and a LaTeX tabular with the requested columns."""
    tex = df.to_latex(index=False, columns=latex_columns, escape=True, na_rep="--")
    df.to_csv(_artifact(ctx.out, name, ".csv"), index=False)
    _artifact(ctx.out, name, ".tex").write_text(tex, encoding="utf-8")


def save_json(ctx: Context, name: str, payload: dict) -> Path:
    """Write a JSON summary with reproducibility information for this run."""
    packages = ("numpy", "scipy", "scikit-learn", "pandas", "matplotlib", "h5py",
                "torch", "phate", "graphtools", "ripser", "dreimac", "statsmodels", "PyYAML")
    provenance = {
        "config_path": str(ctx.config_path), "smoke": ctx.smoke,
        "nwb_sha256": ctx.cfg["data"]["sha256"],
        "seeds": {k: [seed_for(ctx, k, s) for s in ctx.seeds] for k in ctx.fold_ids},
        "fits": ctx.fit_times,
        "versions": {"python": platform.python_version(), **{p: version(p) for p in packages}},
    }
    path = _artifact(ctx.out, name, ".json")
    path.write_text(json.dumps(dict(payload, provenance=provenance), indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")
    return path


def plot_codes(ax: Axes, z: np.ndarray, theta: np.ndarray, title: str) -> None:
    """Plot (n, 2) held-out codes colored by (n,) head directions in radians."""
    ax.scatter(z[:, 0], z[:, 1], c=np.mod(theta, 2 * np.pi), cmap="twilight",
               vmin=0, vmax=2 * np.pi, s=5, linewidths=0, rasterized=True)
    ax.set(xlabel="Code dimension 1 (a.u.)", ylabel="Code dimension 2 (a.u.)",
           title=title, aspect="equal")


def savefig(fig: Figure, ctx: Context, name: str) -> None:
    """Save matching PDF and 300-dpi PNG figures in this run's figure directory."""
    for extension in (".pdf", ".png"):
        fig.savefig(_artifact(ctx.figdir, name, extension), dpi=300, bbox_inches="tight")
