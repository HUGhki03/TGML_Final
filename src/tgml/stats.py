"""Paired block inference for sector-balanced head-direction errors."""

import numpy as np

_TIE_TOL = 1e-9  # Degrees of roundoff allowed when comparing with the margin.


def block_ids(t: np.ndarray, block_s: float = 20.0) -> np.ndarray:
    """Label occupied wall-clock blocks consecutively from zero.

    Parameters
    ----------
    t : (n,) array
        Window times in seconds, in any order.
    block_s : float
        Width in seconds of left-inclusive intervals anchored at min(t).

    Returns
    -------
    (n,) ndarray of int
        Labels in input order. Intervals without windows receive no label.
    """
    t = np.asarray(t, dtype=float)
    if t.ndim != 1 or not np.isfinite(t).all():
        raise ValueError("t must be a finite vector of window times")
    if not np.isfinite(block_s) or block_s <= 0:
        raise ValueError("block_s must be positive and finite")
    if not t.size:
        return np.empty(0, dtype=np.intp)
    start = t.min()
    index = np.floor((t - start) / block_s)
    # Division can round a boundary to either side. Compare in clock units.
    index += (t >= start + (index + 1) * block_s).astype(int)
    index -= (t < start + index * block_s).astype(int)
    return np.unique(index, return_inverse=True)[1]


def _sectors(true_theta: np.ndarray, n_sectors: int) -> np.ndarray:
    theta = np.asarray(true_theta, dtype=float)
    if theta.ndim != 1 or not np.isfinite(theta).all() or n_sectors < 1:
        raise ValueError("need a finite angle vector and a positive sector count")
    edges = np.linspace(0, 2 * np.pi, n_sectors + 1)
    return np.searchsorted(edges[1:-1], theta % (2 * np.pi), side="right")


def _sector_average(sums: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Average sector means along the last axis, skipping unoccupied sectors."""
    occupied = counts > 0
    means = np.divide(sums, counts, out=np.zeros_like(sums), where=occupied)
    n_occupied = occupied.sum(axis=-1)
    total = means.sum(axis=-1)
    return np.divide(total, n_occupied, out=np.full_like(total, np.nan),
                     where=n_occupied > 0)


def sb_mae_from_errors(
    err_deg: np.ndarray, true_theta: np.ndarray,
    weights: np.ndarray | None = None, n_sectors: int = 12,
) -> float:
    """Return equally weighted mean error across occupied true-angle sectors.

    Parameters
    ----------
    err_deg : (n,) array
        Absolute circular errors in degrees. Average training seeds per window
        before calling.
    true_theta : (n,) array
        Measured angles in radians.
    weights : (n,) array, optional
        Nonnegative window weights applied within each sector (default one).
    n_sectors : int
        Number of equal-width sectors starting at zero radians.

    Returns
    -------
    float
        MAE in degrees, or NaN if no sector has positive weight.
    """
    sectors = _sectors(true_theta, n_sectors)
    errors = np.asarray(err_deg, dtype=float)
    if errors.shape != sectors.shape or not np.isfinite(errors).all():
        raise ValueError("each angle requires one finite error")
    if weights is not None:
        weights = np.asarray(weights, dtype=float)
        if (weights.shape != errors.shape or not np.isfinite(weights).all()
                or np.any(weights < 0)):
            raise ValueError("each error requires a finite nonnegative weight")
        errors = errors * weights
    counts = np.bincount(sectors, weights=weights, minlength=n_sectors)
    sums = np.bincount(sectors, weights=errors, minlength=n_sectors).astype(float)
    return float(_sector_average(sums, counts))


def _bootstrap(
    a: np.ndarray, b: np.ndarray, true_theta: np.ndarray, t: np.ndarray,
    block_s: float, n_boot: int, seed: int, margin: float, ci: float,
) -> dict:
    blocks = block_ids(t, block_s)
    n_sectors = 12
    sectors = _sectors(true_theta, n_sectors)
    if (a.shape != b.shape or a.shape[1:] != blocks.shape
            or sectors.shape != blocks.shape or not blocks.size or not a.shape[0]):
        raise ValueError("paired error arrays must share draws, angles and window times")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("errors must be finite")
    if n_boot < 1 or not 0 < ci < 1 or not np.isfinite(margin):
        raise ValueError("need positive n_boot, ci in (0, 1), and a finite margin")

    n_draws = a.shape[0]
    n_blocks = int(blocks.max()) + 1
    cell = blocks * n_sectors + sectors
    n_cells = n_blocks * n_sectors
    counts = np.bincount(cell, minlength=n_cells).reshape(n_blocks, n_sectors)

    # Pairing gives both arms identical sector denominators. Subtracting
    # their numerators before resampling preserves the difference of MAEs.
    sums = np.stack([np.bincount(cell, weights=row, minlength=n_cells)
                     for row in a - b]).reshape(n_draws, n_blocks, n_sectors)
    diff = _sector_average(sums.sum(axis=(0, 1)), counts.sum(axis=0) * n_draws)
    # Arrange all draw/sector totals as columns for a single block-weighted sum.
    columns = sums.transpose(1, 0, 2).reshape(n_blocks, n_draws * n_sectors)

    rng = np.random.default_rng(seed)
    block_probs = np.full(n_blocks, 1 / n_blocks)
    draw_probs = np.full(n_draws, 1 / n_draws)
    boot = np.empty(n_boot)
    # Bound temporary arrays even for a sensitivity run with one block per window.
    batch_size = max(1, 1_000_000 // (n_blocks + n_draws * n_sectors))
    for start in range(0, n_boot, batch_size):
        size = min(batch_size, n_boot - start)
        if n_draws > 1:
            draw_weights = rng.multinomial(n_draws, draw_probs, size=size)
        block_weights = rng.multinomial(n_blocks, block_probs, size=size).astype(float)
        sampled_counts = (block_weights @ counts) * n_draws
        sampled_sums = (block_weights @ columns).reshape(size, n_draws, n_sectors)
        if n_draws > 1:
            totals = np.einsum("bd,bds->bs", draw_weights, sampled_sums)
        else:
            totals = sampled_sums[:, 0, :]
        boot[start:start + size] = _sector_average(totals, sampled_counts)

    tail = (1 - ci) / 2
    lo, hi = np.quantile(boot, [tail, 1 - tail])
    return {
        "diff": float(diff), "lo": float(lo), "hi": float(hi),
        "p_above_margin": float(np.mean(boot <= margin + _TIE_TOL)),
        "p_below_margin": float(np.mean(boot >= margin - _TIE_TOL)),
        "n_blocks": n_blocks, "boot": boot,
    }


def paired_block_bootstrap(
    err_a: np.ndarray, err_b: np.ndarray, true_theta: np.ndarray, t: np.ndarray,
    block_s: float = 20.0, n_boot: int = 10000, seed: int = 0,
    margin: float = 5.0, ci: float = 0.95,
) -> dict:
    """Estimate sector-balanced MAE(A) minus MAE(B) by resampling paired blocks.

    Parameters
    ----------
    err_a, err_b : (n_windows,) arrays
        Absolute circular errors in degrees. The caller averages errors over
        training seeds per window before calling.
    true_theta, t : (n_windows,) arrays
        Measured angles in radians and matching wall-clock times in seconds.
    block_s : float
        Duration in seconds of each resampling block.
    n_boot, seed : int
        Number of resamples and random seed.
    margin, ci : float
        Contrast margin in degrees and central percentile interval mass.

    Returns
    -------
    dict
        Point difference (diff), interval endpoints (lo, hi), the fraction of
        replicates <= margin (p_above_margin) and >= margin (p_below_margin),
        occupied block count (n_blocks), and all n_boot differences (boot).
        Differences within 1e-9 degrees of the margin count in both tails.
    """
    a, b = np.asarray(err_a, dtype=float), np.asarray(err_b, dtype=float)
    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("paired errors must be vectors of per-window errors")
    return _bootstrap(a[None, :], b[None, :], true_theta, t,
                      block_s, n_boot, seed, margin, ci)


def two_level_bootstrap(
    err_a: np.ndarray, err_b: np.ndarray, true_theta: np.ndarray, t: np.ndarray,
    block_s: float = 20.0, n_boot: int = 10000, seed: int = 0,
    margin: float = 5.0, ci: float = 0.95,
) -> dict:
    """Estimate the paired MAE difference across label redraws and time blocks.

    Parameters
    ----------
    err_a, err_b : (n_draws, n_windows) arrays
        Absolute circular errors in degrees, aligned on both axes. The caller
        averages training seeds per draw and window before calling.
    true_theta, t : (n_windows,) arrays
        Angles in radians and common test-window times in seconds.
    block_s, n_boot, seed, margin, ci
        As in paired_block_bootstrap.

    Returns
    -------
    dict
        Same keys as paired_block_bootstrap. Each replicate resamples as many
        paired label sets as observed, then applies one common resample of
        time blocks to every selected set, preserving their shared test data.
    """
    a, b = np.asarray(err_a, dtype=float), np.asarray(err_b, dtype=float)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("two-level errors must have shape (n_draws, n_windows)")
    return _bootstrap(a, b, true_theta, t, block_s, n_boot, seed, margin, ci)


def holm(pvals: list[float]) -> list[float]:
    """Return Holm-adjusted p-values for one family, in original input order."""
    p = np.asarray(pvals, dtype=float)
    if p.ndim != 1 or not np.all((0 <= p) & (p <= 1)):
        raise ValueError("p-values must form a vector of probabilities")
    order = np.argsort(p)
    products = p[order] * np.arange(p.size, 0, -1)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(products))
    return adjusted.tolist()


def classify_gap(lo: float, hi: float, margin: float = 5.0) -> str:
    """Classify a gap in degrees, treating margin ties and NaN bounds as unresolved."""
    if np.isnan(lo) or np.isnan(hi):
        return "unresolved"
    if hi < lo:
        raise ValueError("interval bounds must be ordered")
    if hi < margin - _TIE_TOL:
        return "closed"
    if lo > margin + _TIE_TOL:
        return "open"
    return "unresolved"


def decision_row(
    g_i: tuple[float, float], g_o: tuple[float, float],
    g_m: tuple[float, float], margin: float = 5.0,
) -> str:
    """Map information, ordering and metric gap intervals (degrees) to a conclusion."""
    states = [classify_gap(*bounds, margin) for bounds in (g_i, g_o, g_m)]
    if "unresolved" in states:
        return "Unresolved: no sufficiency claim"
    if states[0] == "open":
        return "Behavioral supervision is necessary for HD information"
    if states[1] == "open":
        return ("The label-free code carries HD but is not an ordered ring; "
                "labels do more than calibrate")
    if states[2] == "open":
        return "Right topology, wrong metric: labels are needed only for calibration"
    return "Intrinsic geometry is sufficient at all three levels"
