"""Training-block Fourier tuning models and held-out variance shares."""

import numpy as np
from scipy.special import xlogy
from sklearn.linear_model import PoissonRegressor

from tgml.config import load_config


def _training_chunks(train_idx, n_rows):
    train = np.sort(np.asarray(train_idx))
    if (train.ndim != 1 or train.dtype.kind not in "iu" or len(train) < 3
            or train[0] < 0 or train[-1] >= n_rows or np.any(np.diff(train) == 0)):
        raise ValueError("train_idx must contain at least three distinct row indices")
    return train, np.array_split(train, 3)


def _design(theta, k_max):
    if k_max < 1:
        raise ValueError("k_max must be positive")
    phase = np.asarray(theta)[:, None] * np.arange(1, k_max + 1)
    features = np.stack((np.cos(phase), np.sin(phase)), axis=-1)
    return np.column_stack((np.ones(len(theta)), features.reshape(len(theta), -1)))


def _ols(X, Y, tr, te):
    coef = np.linalg.lstsq(X[tr], Y[tr], rcond=None)[0]
    return X[te] @ coef


def _poisson(X, Y, tr, te, alpha):
    pred = np.zeros((len(te), Y.shape[1]))
    for u, y in enumerate(Y[tr].T):
        if np.any(y):
            model = PoissonRegressor(alpha=alpha, max_iter=1000, tol=1e-7)
            model.fit(X[tr, 1:], y)
            pred[:, u] = model.predict(X[te, 1:])
    return pred


def _tuning_predictions(design, Y, train, chunks, test, *, poisson):
    k_max = (design.shape[1] - 1) // 2
    scores = np.zeros((k_max, Y.shape[1]))
    alpha = load_config()["decoders"]["poisson_alpha"] if poisson else None

    def predict(X, values, tr, te):
        if poisson:
            return _poisson(X, values, tr, te, alpha)
        return _ols(X, values, tr, te)

    for i, val in enumerate(chunks):
        fit = np.concatenate(chunks[:i] + chunks[i + 1:])
        for k in range(1, k_max + 1):
            pred = predict(design[:, :2*k + 1], Y, fit, val)
            if poisson:
                # Poisson deviance up to terms independent of harmonic order.
                loss = pred - xlogy(Y[val], np.maximum(pred, np.finfo(float).tiny))
            else:
                loss = (Y[val] - pred) ** 2
            scores[k - 1] += loss.sum(axis=0)

    orders = scores.argmin(axis=0) + 1
    pred = np.empty((len(test), Y.shape[1]))
    for k in np.unique(orders):
        cols = orders == k
        pred[:, cols] = predict(design[:, :2*k + 1], Y[:, cols], train, test)
    return pred, orders


def hd_variance_share(
    counts: np.ndarray, theta: np.ndarray, train_idx: np.ndarray,
    test_idx: np.ndarray, k_max: int = 8,
) -> dict:
    """Fit tuning on training rows and score each share on held-out windows.

    Parameters
    ----------
    counts : (n, u) array
        Spike counts per window and unit in chronological row order.
    theta : (n,) array
        Head direction in radians.
    train_idx, test_idx : 1-D integer arrays
        Disjoint training and scoring rows.
    k_max : int
        Largest Fourier harmonic considered in three-chunk blocked validation.

    Returns
    -------
    dict
        Raw pooled supra-Poisson FEV, sqrt-count pooled and equal-weight R²,
        and K, the (u,) OLS orders. Raw log-link Poisson models independently
        select orders by deviance. A zero pooled denominator gives NaN.
        n_constant_units counts units constant on the scoring block. These
        have zero effective Poisson floor, zero variance, and no individual R².
        Pooled residuals include prediction errors from all units.
    """
    train, chunks = _training_chunks(train_idx, len(counts))
    test = np.asarray(test_idx)
    if (test.ndim != 1 or test.dtype.kind not in "iu" or test.size == 0
            or test.min() < 0 or test.max() >= len(counts)):
        raise ValueError("test_idx must contain valid held-out row indices")
    if np.intersect1d(train, test).size:
        raise ValueError("training and test rows must be disjoint")
    X = _design(theta, k_max)
    counts = np.asarray(counts)
    raw_pred, _ = _tuning_predictions(X, counts, train, chunks, test, poisson=True)
    sqrt_counts = np.sqrt(counts, dtype=np.float64)
    sqrt_pred, orders = _tuning_predictions(
        X, sqrt_counts, train, chunks, test, poisson=False,
    )

    y = counts[test]
    constant = np.ptp(y, axis=0) == 0
    varying = ~constant
    floor = y.mean(axis=0)
    floor[constant] = 0.0
    above_floor = (y.var(axis=0) - floor)[varying].sum()
    residual = (((y - raw_pred) ** 2).mean(axis=0) - floor).sum()
    var = sqrt_counts[test].var(axis=0)
    var[constant] = 0.0
    mse = ((sqrt_counts[test] - sqrt_pred) ** 2).mean(axis=0)
    equal_weight = np.mean(1 - mse[varying] / var[varying]) if varying.any() else np.nan
    return {
        "supra_poisson_share": float(1 - residual / above_floor) if above_floor != 0 else np.nan,
        "sqrt_total_share": float(1 - mse.sum() / var.sum()) if varying.any() else np.nan,
        "equal_weight_r2": float(equal_weight),
        "n_constant_units": int(constant.sum()),
        "K": orders,
    }


def poisson_surrogate(
    counts: np.ndarray, theta: np.ndarray, train_idx: np.ndarray,
    seed: int, k_max: int = 8,
) -> np.ndarray:
    """Draw independent counts around the training-fitted Poisson tuning curves.

    Parameters
    ----------
    counts : (n, u) array
        Spike counts per window and unit.
    theta : (n,) array
        Head direction in radians along the observed trajectory.
    train_idx : 1-D integer array
        Rows available for fitting and blocked harmonic selection.
    seed : int
        Poisson sampling seed.
    k_max : int
        Maximum Fourier harmonic order.

    Returns
    -------
    (n, u) integer array
        Synthetic counts per window and unit.
    """
    train, chunks = _training_chunks(train_idx, len(counts))
    pred, _ = _tuning_predictions(
        _design(theta, k_max), np.asarray(counts), train, chunks,
        np.arange(len(counts)), poisson=True,
    )
    return np.random.default_rng(seed).poisson(pred)
