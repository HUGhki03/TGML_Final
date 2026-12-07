"""Rotation-symmetrized population tuning and Poisson surrogates."""

import numpy as np


_TAU = 2 * np.pi
last_surrogate_info: dict[str, int] = {"n_moment": 0, "n_argmax": 0, "n_flat": 0}


def _curves(counts, theta, n_bins):
    if n_bins < 2 or len(theta) == 0:
        raise ValueError("tuning curves require occupied windows and at least two bins")
    centers = (np.arange(n_bins) + 0.5) * _TAU / n_bins
    bins = np.floor(np.mod(theta, _TAU) * n_bins / _TAU).astype(int) % n_bins
    occupancy = np.bincount(bins, minlength=n_bins)
    curves = np.zeros((n_bins, counts.shape[1]))
    np.add.at(curves, bins, counts)
    seen = occupancy > 0
    curves[seen] /= occupancy[seen, None]
    # Sparse training designs may leave angular bins empty. Interpolate
    # across those gaps, including the gap spanning the angular origin.
    if not seen.all():
        for curve in curves.T:
            curve[~seen] = np.interp(centers[~seen], centers[seen], curve[seen], period=_TAU)
    return centers, curves


def _wrap_2pi(angles):
    wrapped = np.remainder(angles, _TAU)
    # The remainder of a tiny negative angle can round to the period.
    return np.where(wrapped >= _TAU, 0.0, wrapped)


def _directions(centers, curves):
    # Centering removes the uniform component (zero first circular moment).
    moment = np.exp(1j * centers) @ (curves - curves.mean(axis=0))
    flat = np.ptp(curves, axis=0) == 0
    use_argmax = ~flat & (np.abs(moment) < 1e-8 * curves.sum(axis=0))
    direction = np.angle(moment)
    direction[use_argmax] = centers[np.argmax(curves[:, use_argmax], axis=0)]
    direction[flat] = 0.0
    rules = np.where(flat, "flat", np.where(use_argmax, "argmax", "moment"))
    return _wrap_2pi(direction), rules


def preferred_directions(
    counts: np.ndarray, theta: np.ndarray, n_bins: int = 72, return_rule: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Find the preferred direction of each occupancy-corrected tuning curve.

    Parameters
    ----------
    counts : (n, u) array
        Spike counts in each window.
    theta : (n,) array
        Head direction in radians.
    n_bins : int
        Number of equal-width angular bins.
    return_rule : bool
        Include the rule used for each unit.

    Returns
    -------
    directions : (u,) array
        Directions in radians in [0, 2π). Flat curves use zero. Other curves
        use the first maximal bin center if the first moment length is below
        1e-8 times the curve sum, and the moment angle otherwise.
    rules : (u,) array of str, optional
        With return_rule=True, also return "moment", "argmax", or "flat" per unit.
    """
    directions, rules = _directions(*_curves(np.asarray(counts), theta, n_bins))
    return (directions, rules) if return_rule else directions


def symmetrized_surrogate(
    counts: np.ndarray, theta: np.ndarray, train_idx: np.ndarray,
    seed: int, n_units: int | None = None, n_bins: int = 72,
) -> np.ndarray:
    """Align training tuning curves, average, and rotate the common shape.

    Parameters
    ----------
    counts : (n, u) array
        Spike counts in each window.
    theta : (n,) array
        Real direction sequence in radians.
    train_idx : 1-D integer array
        Windows used for occupancy correction and tuning estimation.
    seed : int
        Seed for the independent Poisson draws.
    n_units : int, optional
        Number of evenly spaced directions. Defaults to u.
    n_bins : int
        Number of equal-width bins for estimating each training curve.

    Returns
    -------
    (n, n_units) integer array
        Counts with the common tuning shape sampled along theta.

    Notes
    -----
    Each successful call updates last_surrogate_info with the number of
    training curves aligned by each preferred-direction rule.
    """
    counts, theta = np.asarray(counts), np.asarray(theta)
    if n_units is None:
        n_units = counts.shape[1]
    if n_units < 1:
        raise ValueError("n_units must be positive")
    centers, curves = _curves(counts[train_idx], theta[train_idx], n_bins)
    directions, rules = _directions(centers, curves)
    aligned = [
        np.interp(centers + pd, centers, curve, period=_TAU)
        for pd, curve in zip(directions, curves.T)
    ]
    shape = np.mean(aligned, axis=0)
    evenly_spaced = np.arange(n_units) * _TAU / n_units
    rates = np.interp(theta[:, None] - evenly_spaced, centers, shape, period=_TAU)
    simulated = np.random.default_rng(seed).poisson(rates)
    last_surrogate_info.update({
        f"n_{rule}": int(np.count_nonzero(rules == rule))
        for rule in ("moment", "argmax", "flat")
    })
    return simulated
