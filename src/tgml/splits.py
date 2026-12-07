"""Blocked wake folds and coverage-controlled training sets."""

from dataclasses import dataclass

import numpy as np

from tgml.config import load_config


@dataclass
class Fold:
    """Fold number and sorted int64 row indices into the wake windows."""

    k: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


def make_folds(
    t: np.ndarray,
    n_blocks: int = 5,
    guard_s: float = 20.0,
    t_start: float | None = None,
    t_stop: float | None = None,
) -> list[Fold]:
    """Split window starts by elapsed time, retaining guards on the training side.

    Parameters
    ----------
    t : (n,) ndarray
        Window starts in seconds.
    n_blocks : int
        Number of equal-duration blocks. Each fold tests one and validates
        on the next, wrapping the validation block at the end.
    guard_s : float
        Minimum distance in seconds from a training start to a held-out boundary.
    t_start, t_stop : float, optional
        Bounds of the wake epoch in seconds. Defaults span observed starts
        plus one bin, inferred from the smallest positive spacing.
    """
    t = np.asarray(t, dtype=np.float64)
    if t.ndim != 1 or t.size == 0 or not np.isfinite(t).all():
        raise ValueError("t must be a nonempty vector of finite window starts")
    if n_blocks < 3 or not np.isfinite(guard_s) or guard_s < 0:
        raise ValueError("need at least three blocks and a nonnegative finite guard")
    if t_start is None:
        t_start = t.min()
    if t_stop is None:
        spacings = np.diff(np.unique(t))
        if not spacings.size:
            raise ValueError("provide t_stop when the bin width cannot be inferred")
        t_stop = t.max() + spacings.min()
    if not (
        np.isfinite(t_start) and np.isfinite(t_stop)
        and t_start <= t.min() <= t.max() < t_stop
    ):
        raise ValueError("window starts must lie in the finite epoch [t_start, t_stop)")

    edges = np.linspace(t_start, t_stop, n_blocks + 1)
    block = np.searchsorted(edges[1:-1], t, side="right")
    folds = []
    for k in range(n_blocks):
        val = (k + 1) % n_blocks
        held_out = np.isin(np.arange(n_blocks), [k, val])
        train = ~held_out[block]
        # The epoch ends are not adjacent in physical time.
        for boundary in edges[1:-1][held_out[:-1] != held_out[1:]]:
            train &= np.abs(t - boundary) >= guard_s
        folds.append(Fold(
            k=k,
            train_idx=np.flatnonzero(train),
            val_idx=np.flatnonzero(block == val),
            test_idx=np.flatnonzero(block == k),
        ))
    return folds


def sector_of(theta: np.ndarray, n_sectors: int = 12) -> np.ndarray:
    """Assign angles in radians to left-inclusive equal-width sectors starting at zero.

    Returns
    -------
    ndarray
        Integer sector identifiers with the same shape as `theta`.
    """
    theta = np.asarray(theta, dtype=np.float64)
    if n_sectors < 1 or not np.isfinite(theta).all():
        raise ValueError("need finite angles and a positive sector count")
    edges = np.linspace(0.0, 2 * np.pi, n_sectors + 1)
    return np.searchsorted(edges[1:-1], theta % (2 * np.pi), side="right")


def sample_training(
    train_idx: np.ndarray,
    theta: np.ndarray,
    design: str,
    n: int,
    seed: int,
    placement: int = 0,
    cfg: dict | None = None,
) -> np.ndarray:
    """Draw sorted training indices without replacement.

    Parameters
    ----------
    train_idx : (m,) ndarray
        Available wake-window indices after applying the fold's guards.
    theta : (n_windows,) ndarray
        Session angles in radians, used only for stratified designs.
    design : {"natural", "balanced", "13to1"}
        Uniform window sampling, equal sector quotas, or contiguous scarce sectors.
    n : int
        Number of windows; stratified quotas must add up to this total.
    seed : int
        Seed for an independent NumPy generator.
    placement : int
        Index of the scarce sector group for the 13:1 design.
    cfg : dict, optional
        Configuration containing sector counts and quotas under `splits`.
    """
    pool = np.asarray(train_idx)
    if (pool.ndim != 1 or pool.dtype.kind not in "iu"
            or np.unique(pool).size != pool.size):
        raise ValueError("train_idx must be a vector of unique integer indices")
    if n < 0 or np.any(pool < 0) or np.any(pool >= len(theta)):
        raise ValueError("invalid sample size or training index")
    rng = np.random.default_rng(seed)
    if design == "natural":
        if n > pool.size:
            raise ValueError(f"natural design needs {n} windows; {pool.size} available")
        return np.sort(rng.choice(pool, size=n, replace=False))

    splits = (load_config() if cfg is None else cfg)["splits"]
    n_sectors = splits["n_sectors"]
    sectors = sector_of(np.asarray(theta)[pool], n_sectors)
    if design == "balanced":
        per_sector = n // n_sectors if cfg is None else splits["balanced_per_sector"]
        quotas = np.full(n_sectors, per_sector, dtype=int)
    elif design == "13to1":
        imbalanced = splits["imbalanced"]
        width = imbalanced["scarce_width"]
        start = placement * width
        if width < 1 or start < 0 or start + width > n_sectors:
            raise ValueError(f"invalid placement {placement} for width {width}")
        quotas = np.full(n_sectors, imbalanced["common_per_sector"], dtype=int)
        quotas[start:start + width] = imbalanced["scarce_per_sector"]
    else:
        raise ValueError(f"unknown coverage design {design!r}")
    if np.any(quotas < 0) or quotas.sum() != n:
        raise ValueError(
            f"sector quotas {quotas.tolist()} must be nonnegative and sum to n={n}"
        )
    draws = []
    for sector, quota in enumerate(quotas):
        eligible = pool[sectors == sector]
        if eligible.size < quota:
            raise ValueError(
                f"sector {sector} needs {quota} windows; {eligible.size} available"
            )
        draws.append(rng.choice(eligible, size=quota, replace=False))
    return np.sort(np.concatenate(draws))


def label_mask(n_train: int, n_labels: int, seed: int) -> np.ndarray:
    """Return an (n_train,) boolean mask of n_labels uniformly sampled rows."""
    if not 0 <= n_labels <= n_train:
        raise ValueError(f"cannot label {n_labels} of {n_train} training windows")
    mask = np.zeros(n_train, dtype=bool)
    indices = np.random.default_rng(seed).choice(n_train, size=n_labels, replace=False)
    mask[indices] = True
    return mask
