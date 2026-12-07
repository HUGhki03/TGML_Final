"""Persistent H1 of population clouds and independent unit-shift controls."""

from collections.abc import Callable

import numpy as np
from ripser import ripser
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


def maxmin(X: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Sample distinct landmark indices by greedy Euclidean farthest point.

    Parameters
    ----------
    X : (windows, features) array
        Point cloud.
    n : int
        Requested number of landmarks, capped at the number of windows.
    seed : int
        Seed for the initial point. Distance ties go to the first eligible row.

    Returns
    -------
    (min(n, windows),) integer array
        Landmark indices in selection order.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or len(X) == 0 or n < 1:
        raise ValueError("maxmin needs a nonempty cloud and a positive landmark count")
    indices = np.empty(min(len(X), n), dtype=int)
    nearest = np.full(len(X), np.inf)
    j = np.random.default_rng(seed).integers(len(X))
    for i in range(len(indices)):
        indices[i] = j
        delta = X - X[j]
        np.minimum(nearest, np.einsum("ij,ij->i", delta, delta), out=nearest)
        nearest[j] = -np.inf
        j = nearest.argmax()
    return indices


def _cloud(X, params, density_filter):
    X = np.asarray(X)
    dims = min(params["pca_dims"], *X.shape)
    P = PCA(n_components=dims, svd_solver="full").fit_transform(X)
    keep = np.arange(len(P))
    if density_filter:
        k = params["density_k"]
        if len(P) <= k:
            raise ValueError("density filtering requires more points than density_k")
        # Querying the fitted cloud with X=None excludes each row itself.
        nn = NearestNeighbors(n_neighbors=k).fit(P)
        radii = nn.kneighbors()[0][:, -1]
        n_keep = round(len(P) * (1 - params["density_drop"]))
        keep = np.sort(np.argsort(radii, kind="stable")[:n_keep])
    return P[keep], keep


def loop_stats(X: np.ndarray, seed: int, cfg: dict, density_filter: bool) -> dict:
    """Summarize H1 persistence after PCA and greedy landmark sampling.

    Parameters
    ----------
    X : (n, d) array
        Preprocessed Euclidean coordinates, e.g. square-root spike counts.
    seed : int
        Seed for the initial landmark.
    cfg : dict
        Project configuration with a topology section.
    density_filter : bool
        Drop the configured fraction with the largest k-neighbor radii.

    Returns
    -------
    dict
        Descending H1 lifetimes, first/second ratio (NaN for no loop, infinity
        for one), point count before landmark sampling, and (m, 2) diagram.
    """
    params = cfg["topology"]
    P, keep = _cloud(X, params, density_filter)
    landmarks = maxmin(P, params["n_landmarks"], seed)
    dgm = ripser(P[landmarks], maxdim=params["maxdim"])["dgms"][1]
    life = np.sort(dgm[:, 1] - dgm[:, 0])[::-1].tolist()
    ratio = np.inf if life else np.nan
    if len(life) >= 2:
        ratio = life[0] / life[1]
    return {"lifetimes": life, "ratio": ratio, "n_points": len(keep), "dgm1": dgm}


def unit_shift_null(
    counts: np.ndarray, seed: int, n_shuffles: int, cfg: dict,
    density_filter: bool, transform: Callable = np.sqrt, valid: np.ndarray | None = None,
) -> dict:
    """Rerun the complete topology pipeline after each independent unit shift.

    Parameters
    ----------
    counts : (n, u) array
        Raw counts ordered in time.
    seed : int
        Seed for independent lags. As in the probe, the landmark seed is
        held fixed across the observed and shuffled clouds.
    n_shuffles : int
        Number of null replicates.
    cfg : dict
        Topology settings and bin width (data.bin_s, in seconds).
    density_filter : bool
        Apply the same density filter as the observed analysis.
    transform : callable
        Convert shifted raw counts to the input coordinates for PCA.
    valid : (n,) boolean array, optional
        Tracking-valid bins on the complete time grid. Each unit shifts across
        all n bins before this mask selects the rows passed to transform.
        By default all rows enter the pipeline.

    Returns
    -------
    dict
        Arrays max_lifetime and ratio, each (n_shuffles,). Empty diagrams
        contribute zero maximum lifetime and an undefined ratio.
    """
    counts = np.asarray(counts)
    n, units = counts.shape
    if valid is not None:
        valid = np.asarray(valid)
        if valid.dtype != bool or valid.shape != (n,) or not np.any(valid):
            raise ValueError("valid must be a boolean mask selecting rows of counts")
    lag_min = int(np.ceil(cfg["topology"]["min_shift_s"] / cfg["data"]["bin_s"]))
    if n < 2 * lag_min:
        raise ValueError("series too short for the minimum circular lag")
    rng = np.random.default_rng(seed)
    longest = np.empty(n_shuffles)
    ratios = np.empty(n_shuffles)
    for i in range(n_shuffles):
        shifted = np.empty_like(counts)
        for u, lag in enumerate(rng.integers(lag_min, n - lag_min + 1, units)):
            shifted[:, u] = np.roll(counts[:, u], lag)
        if valid is not None:
            shifted = shifted[valid]
        X = np.sqrt(shifted, dtype=np.float64) if transform is np.sqrt else transform(shifted)
        stats = loop_stats(X, seed, cfg, density_filter)
        longest[i] = max(stats["lifetimes"], default=0.0)
        ratios[i] = stats["ratio"]
    return {"max_lifetime": longest, "ratio": ratios}


def circular_coordinate_report(X: np.ndarray, seed: int, cfg: dict) -> dict:
    """Compute the longest density-filtered H1 bar's coordinate and coverage.

    Parameters
    ----------
    X : (n, d) array
        Preprocessed coordinates, as for loop_stats.
    seed : int
        Seed for the first greedy landmark.
    cfg : dict
        Project configuration with a topology section.

    Returns
    -------
    dict
        kept contains the (m,) retained row indices in ascending order.
        coord contains their angles in radians in [0, 2π), with NaN outside
        the open landmark balls. n_uncovered counts those rows. cover_radius
        is the actual landmark ball radius in PCA-space distance units.
    """
    from dreimac import CircularCoords

    params = cfg["topology"]
    P, keep = _cloud(X, params, True)
    # Ripser's greedy permutation always starts at row zero.
    order = np.arange(len(P))
    first = np.random.default_rng(seed).integers(len(P))
    order[0], order[first] = order[first], order[0]
    cc = CircularCoords(P[order], n_landmarks=min(params["n_landmarks"], len(P)), prime=41)
    if len(cc.dgms_[1]) == 0:
        raise ValueError("no persistent H1 class for a circular coordinate")
    birth, death = cc.dgms_[1][0]
    standard_range = 2 * birth < death
    lower = birth if standard_range else birth / 2
    upper = death / 2
    nearest = cc.dist_land_data_.min(axis=0)
    # DREiMac interpolates the radius over [lower, upper]. Keep its default
    # midpoint if it covers every point reachable before the class dies.
    farthest_reachable = nearest[nearest < upper].max()
    perc = 0.5
    if farthest_reachable >= (lower + upper) / 2:
        # Aim halfway from that point to the upper limit: the balls are open.
        perc = 0.5 * (1 + (farthest_reachable - lower) / (upper - lower))
    phi = cc.get_coordinates(perc=perc, cocycle_idx=0, standard_range=standard_range)
    uncovered = nearest >= cc.r_cover_
    wrapped = np.mod(phi, 2 * np.pi)
    wrapped[uncovered] = np.nan
    coordinate = np.empty(len(P))
    coordinate[order] = wrapped
    return {"kept": keep, "coord": coordinate, "n_uncovered": int(uncovered.sum()),
            "cover_radius": float(cc.r_cover_)}


def circular_coordinate(
    X: np.ndarray, seed: int, cfg: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Return retained row indices and aligned angles for an (n, d) cloud.

    Both arrays have shape (m,). Angles are in radians in [0, 2π), with NaN
    for uncovered windows. See circular_coordinate_report for cover details.
    """
    report = circular_coordinate_report(X, seed, cfg)
    return report["kept"], report["coord"]
