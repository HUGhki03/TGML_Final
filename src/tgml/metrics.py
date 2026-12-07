"""Circular error metrics for head-direction predictions."""

import numpy as np

from tgml.splits import sector_of


def circ_err_deg(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Return absolute shortest-arc errors in degrees for angles in radians."""
    delta = np.asarray(pred, dtype=np.float64) - np.asarray(true, dtype=np.float64)
    return np.rad2deg(np.abs((delta + np.pi) % (2 * np.pi) - np.pi))


def per_sector_mae(
    pred: np.ndarray, true: np.ndarray, n_sectors: int = 12
) -> np.ndarray:
    """Return mean error (degrees) per true-angle sector, NaN where empty.

    Parameters
    ----------
    pred, true : (n,) array of float
        Predicted and measured head directions in radians.
    n_sectors : int
        Number of equal-width sectors spanning a full turn.
    """
    true = np.asarray(true)
    if true.ndim != 1 or np.shape(pred) != true.shape:
        raise ValueError("pred and true must be matching one-dimensional arrays")
    sectors = sector_of(true, n_sectors)
    counts = np.bincount(sectors, minlength=n_sectors)
    sums = np.bincount(sectors, weights=circ_err_deg(pred, true), minlength=n_sectors)
    return np.divide(sums, counts, out=np.full(n_sectors, np.nan), where=counts > 0)


def sector_balanced_mae(
    pred: np.ndarray, true: np.ndarray, n_sectors: int = 12
) -> float:
    """Average MAE in degrees with equal weight per occupied true-angle sector.

    Both angle arrays have shape (n,) and units of radians.
    """
    errors = per_sector_mae(pred, true, n_sectors)
    if len(true) == 0:
        return float("nan")
    occupied = np.unique(sector_of(true, n_sectors))
    return float(errors[occupied].mean())
