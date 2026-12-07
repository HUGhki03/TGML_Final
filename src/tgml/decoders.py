"""Reference head-direction decoders for windowed spike counts."""

from typing import Self

import numpy as np
from sklearn.linear_model import PoissonRegressor, Ridge
from sklearn.metrics import mean_poisson_deviance
from sklearn.model_selection import KFold


def harmonics(theta: np.ndarray, K: int) -> np.ndarray:
    """Build the real Fourier basis for a vector of angles.

    Parameters
    ----------
    theta : (n,) array
        Angles in radians.
    K : int
        Highest harmonic, with zero requesting only the constant.

    Returns
    -------
    (n, 2*K + 1) ndarray
        Columns are one followed by cosine and sine for each order.
    """
    theta = np.asarray(theta, dtype=float)
    if theta.ndim != 1 or not np.isfinite(theta).all():
        raise ValueError("theta must be a finite vector of angles in radians")
    if K < 0:
        raise ValueError("K must be nonnegative")
    columns = [np.ones(len(theta))]
    for k in range(1, K + 1):
        columns.extend((np.cos(k * theta), np.sin(k * theta)))
    return np.column_stack(columns)


def _counts(counts: np.ndarray) -> np.ndarray:
    counts = np.asarray(counts, dtype=float)
    if counts.ndim != 2 or counts.shape[1] == 0:
        raise ValueError("counts must have shape (windows, units)")
    if not np.isfinite(counts).all() or np.any(counts < 0):
        raise ValueError("counts must be finite and nonnegative")
    return counts


def _poisson_rates(
    x: np.ndarray, y: np.ndarray, query: np.ndarray, alpha: float
) -> np.ndarray:
    # A silent training cell has no finite log-link intercept. The probe's
    # floor keeps it angle-independent and its log likelihood well defined.
    rate_floor = 1e-6
    if not y.any():
        return np.full(len(query), rate_floor)
    model = PoissonRegressor(alpha=alpha, tol=1e-7, max_iter=1000)
    model.fit(x, y)
    return np.maximum(model.predict(query), rate_floor)


class BayesDecoder:
    """Independent-Poisson MAP decoder with a flat prior on angle bins.

    Attributes
    ----------
    K_ : (n_units,) ndarray
        Harmonic order selected separately for each unit.
    rate_grid_ : (n_bins, n_units) ndarray
        Expected spike counts per window at the bin centers in `grid_`.
    """

    def __init__(
        self, k_max: int = 8, alpha: float = 1e-4, n_bins: int = 360
    ) -> None:
        if k_max < 1 or n_bins < 1 or alpha < 0:
            raise ValueError("k_max and n_bins must be positive and alpha nonnegative")
        self.k_max = k_max
        self.alpha = alpha
        self.n_bins = n_bins

    def fit(self, counts: np.ndarray, theta: np.ndarray) -> Self:
        """Select orders by three contiguous validation chunks, then refit.

        Parameters
        ----------
        counts : (n, n_units) array
            Spike counts per window. Supply training rows in time order.
        theta : (n,) array
            Training head angles in radians in the same order as counts.
        """
        counts = _counts(counts)
        # PoissonRegressor fits its own unpenalized intercept.
        design = harmonics(theta, self.k_max)[:, 1:]
        if len(design) != len(counts) or len(design) < 3:
            raise ValueError("supply at least three paired training rows")
        n_units = counts.shape[1]
        scores = np.zeros((self.k_max, n_units))
        for train, valid in KFold(n_splits=3, shuffle=False).split(design):
            for k in range(1, self.k_max + 1):
                x_train = design[train, :2 * k]
                x_valid = design[valid, :2 * k]
                for unit in range(n_units):
                    rates = _poisson_rates(
                        x_train, counts[train, unit], x_valid, self.alpha
                    )
                    deviance = mean_poisson_deviance(counts[valid, unit], rates)
                    scores[k - 1, unit] += len(valid) * deviance

        orders = scores.argmin(axis=0) + 1
        grid = (np.arange(self.n_bins) + 0.5) * (2 * np.pi / self.n_bins)
        grid_design = harmonics(grid, self.k_max)[:, 1:]
        rate_grid = np.empty((self.n_bins, n_units))
        for unit, k in enumerate(orders):
            rate_grid[:, unit] = _poisson_rates(
                design[:, :2 * k], counts[:, unit], grid_design[:, :2 * k], self.alpha
            )
        self.K_, self.grid_, self.rate_grid_ = orders, grid, rate_grid
        return self

    def predict(self, counts: np.ndarray) -> np.ndarray:
        """Decode (n, n_units) counts per window to (n,) angles in radians."""
        counts = _counts(counts)
        log_likelihood = counts @ np.log(self.rate_grid_).T
        log_likelihood -= self.rate_grid_.sum(axis=1)
        return self.grid_[log_likelihood.argmax(axis=1)]


class RidgeDecoder:
    """Ridge regression from square-root spike counts to cosine and sine."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha

    def fit(self, counts: np.ndarray, theta: np.ndarray) -> Self:
        """Fit (n, n_units) counts per window against (n,) angles in radians."""
        targets = harmonics(theta, 1)[:, 1:]
        self.model_ = Ridge(alpha=self.alpha).fit(np.sqrt(_counts(counts)), targets)
        return self

    def predict(self, counts: np.ndarray) -> np.ndarray:
        """Decode (n, n_units) counts per window to (n,) angles in radians."""
        x, y = self.model_.predict(np.sqrt(_counts(counts))).T
        return np.arctan2(y, x)
