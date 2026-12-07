"""Head-angle readouts and winding diagnostics for frozen two-dimensional codes."""

from typing import Self

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.special import softmax
from sklearn.linear_model import Ridge

from tgml.decoders import harmonics


_TAU = 2 * np.pi


def _codes(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    if z.ndim != 2 or z.shape[1] != 2 or not np.isfinite(z).all():
        raise ValueError("codes must be a finite (n, 2) array")
    return z


def _angles(theta: np.ndarray, n: int) -> np.ndarray:
    theta = np.asarray(theta, dtype=float)
    if n == 0 or theta.shape != (n,) or not np.isfinite(theta).all():
        raise ValueError("supply one finite angle for each labeled code")
    return theta


def _frame(z: np.ndarray) -> tuple[np.ndarray, float]:
    if len(z) == 0:
        raise ValueError("supply at least one training code")
    origin = z.mean(axis=0)
    rms = np.sqrt(np.mean(np.sum((z - origin) ** 2, axis=1)))
    return origin, float(rms) if rms else 1.0


def _taubin_center(xy: np.ndarray) -> np.ndarray:
    """Taubin SVD in centered, unit-RMS coordinates."""
    if len(xy) < 3 or not xy.any():
        return np.zeros(2)
    # Eliminating the circle equation's intercept and imposing Taubin's
    # gradient constraint gives this ordinary smallest-singular-vector fit.
    r2 = np.sum(xy**2, axis=1)
    design = np.column_stack(((r2 - r2.mean()) / 2, xy))
    _, _, vt = np.linalg.svd(design, full_matrices=False)
    a, b, c = vt[-1]
    if abs(a) <= np.finfo(float).eps:
        # A straight line has no finite circle center; use its centroid.
        return np.zeros(2)
    return -np.array([b, c]) / a


def taubin_circle(z: np.ndarray) -> tuple[np.ndarray, float]:
    """Fit a Taubin circle to (n, 2) codes.

    Returns
    -------
    center : (2,) ndarray
        Center in the original code coordinates.
    radius : float
        Algebraic circle radius in the original code units.
    """
    z = _codes(z)
    origin, scale = _frame(z)
    xy = (z - origin) / scale
    center = _taubin_center(xy)
    radius = np.sqrt(np.mean(np.sum((xy - center) ** 2, axis=1)))
    return origin + scale * center, float(scale * radius)


class RigidReadout:
    """Align a label-free Fourier curve's normalized arc length to head angle."""

    def __init__(self, n_harmonics: int = 4) -> None:
        if n_harmonics < 0:
            raise ValueError("n_harmonics must be nonnegative")
        self.n_harmonics = n_harmonics

    def fit(self, z_all: np.ndarray, z_lab: np.ndarray, theta_lab: np.ndarray) -> Self:
        """Fit the curve on all training codes and align it using paired labels.

        Parameters
        ----------
        z_all : (n_train, 2) array
            All training codes, including unlabeled windows.
        z_lab : (n_lab, 2) array
            Training codes with behavioral labels.
        theta_lab : (n_lab,) array
            Head angles in radians, in the same order as z_lab.
        """
        z_all, z_lab = _codes(z_all), _codes(z_lab)
        theta_lab = _angles(theta_lab, len(z_lab))
        origin, self._scale = _frame(z_all)
        xy = (z_all - origin) / self._scale
        center = _taubin_center(xy)
        self.center_ = origin + self._scale * center
        x, y = (xy - center).T
        design = harmonics(np.arctan2(y, x), self.n_harmonics)
        coef = np.linalg.lstsq(design, np.hypot(x, y), rcond=None)[0]

        # In polar coordinates speed is hypot(r, dr/dpsi). Include both
        # endpoints so interpolation also integrates the last arc to the seam.
        self._grid = np.linspace(0, _TAU, 4097)
        grid_design = harmonics(self._grid, self.n_harmonics)
        orders = np.arange(1, self.n_harmonics + 1)
        derivative = np.zeros_like(coef)
        derivative[1::2] = orders * coef[2::2]
        derivative[2::2] = -orders * coef[1::2]
        speed = np.hypot(grid_design @ coef, grid_design @ derivative)
        length = cumulative_trapezoid(speed, self._grid, initial=0)
        self._arc = length / length[-1] if length[-1] else self._grid / _TAU

        angle = _TAU * self.arc_coordinate(z_lab)
        signs = np.array([1, -1])
        offsets = theta_lab[:, None] - angle[:, None] * signs
        resultants = np.mean(np.exp(1j * offsets), axis=0)
        best = np.argmax(np.abs(resultants))
        self.s_ = int(signs[best])
        self.phi_ = float(np.angle(resultants[best]))
        return self

    def arc_coordinate(self, z: np.ndarray) -> np.ndarray:
        """Map (n, 2) codes onto (n,) normalized arc lengths in [0, 1)."""
        x, y = ((_codes(z) - self.center_) / self._scale).T
        psi = np.arctan2(y, x) % _TAU
        return np.interp(psi, self._grid, self._arc) % 1.0

    def predict(self, z: np.ndarray) -> np.ndarray:
        """Return (n,) head angles in radians for (n, 2) codes."""
        return (self.phi_ + self.s_ * _TAU * self.arc_coordinate(z)) % _TAU

    def radial_cv(self, z: np.ndarray) -> float:
        """Return std/mean of radii for (n, 2) codes about the training center."""
        radii = np.linalg.norm((_codes(z) - self.center_) / self._scale, axis=1)
        mean = radii.mean()
        return float(radii.std() / mean) if mean else float("nan")


class MonotoneReadout(RigidReadout):
    """Learn a monotone piecewise-linear circle map with R0's orientation."""

    def __init__(self, n_knots: int = 6, n_harmonics: int = 4) -> None:
        super().__init__(n_harmonics)
        if n_knots < 1:
            raise ValueError("n_knots must be positive")
        self.n_knots = n_knots

    def _basis(self, z: np.ndarray) -> np.ndarray:
        # Fraction traversed of each consecutive knot interval.
        position = self.arc_coordinate(z) * self.n_knots
        return np.clip(position[:, None] - np.arange(self.n_knots), 0, 1)

    def fit(self, z_all: np.ndarray, z_lab: np.ndarray, theta_lab: np.ndarray) -> Self:
        """Fit R0 and calibrate its map on (n_lab,) labeled angles in radians."""
        super().fit(z_all, z_lab, theta_lab)
        basis = self._basis(z_lab)
        signed_turn = self.s_ * _TAU

        def objective(params: np.ndarray) -> tuple[float, np.ndarray]:
            increments = softmax(params[:-1])
            mapped = basis @ increments
            residual = params[-1] + signed_turn * mapped - theta_lab
            slope = np.sin(residual) / len(residual)
            # d(mapped)/d(logit_j) = increment_j * (basis_j - mapped).
            grad = signed_turn * increments * (basis.T @ slope - mapped @ slope)
            return float(np.mean(1 - np.cos(residual))), np.r_[grad, slope.sum()]

        initial = np.r_[np.zeros(self.n_knots), self.phi_]
        result = minimize(objective, initial, method="L-BFGS-B", jac=True)
        if not result.success:
            raise RuntimeError(f"monotone readout fit failed: {result.message}")
        self.increments_ = softmax(result.x[:-1])
        self.phi_ = float(result.x[-1])
        return self

    def predict(self, z: np.ndarray) -> np.ndarray:
        """Return (n,) calibrated head angles in radians for (n, 2) codes."""
        return (self.phi_ + self.s_ * _TAU * (self._basis(z) @ self.increments_)) % _TAU


class KNNReadout:
    """Circular mean of nearest labeled codes under Euclidean distance."""

    def __init__(self, max_k: int = 10) -> None:
        if max_k < 1:
            raise ValueError("max_k must be positive")
        self.max_k = max_k

    def fit(self, z_all: np.ndarray, z_lab: np.ndarray, theta_lab: np.ndarray) -> Self:
        """Index (n_lab, 2) labeled codes and their (n_lab,) angles in radians."""
        z_lab = _codes(z_lab)
        theta_lab = _angles(theta_lab, len(z_lab))
        self.k_ = min(self.max_k, (len(z_lab) + 11) // 12)
        # Neighbor order is invariant to the common scalar normalization.
        self._tree = cKDTree(z_lab, copy_data=True)
        self._directions = np.exp(1j * theta_lab)
        return self

    def predict(self, z: np.ndarray) -> np.ndarray:
        """Return (n,) circular-mean head angles in radians for (n, 2) codes."""
        _, indices = self._tree.query(_codes(z), k=np.arange(1, self.k_ + 1))
        return np.angle(self._directions[indices].mean(axis=1))


class AffineReadout:
    """Ridge reference from isotropically scaled 2-D codes to cosine and sine."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha

    def fit(self, z_all: np.ndarray, z_lab: np.ndarray, theta_lab: np.ndarray) -> Self:
        """Scale on (n_train, 2) codes and fit on (n_lab,) angles in radians."""
        z_lab = _codes(z_lab)
        theta_lab = _angles(theta_lab, len(z_lab))
        self._origin, self._scale = _frame(_codes(z_all))
        targets = np.column_stack((np.cos(theta_lab), np.sin(theta_lab)))
        normalized = (z_lab - self._origin) / self._scale
        self._model = Ridge(alpha=self.alpha).fit(normalized, targets)
        return self

    def predict(self, z: np.ndarray) -> np.ndarray:
        """Return (n,) head angles in radians for (n, 2) codes."""
        x, y = self._model.predict((_codes(z) - self._origin) / self._scale).T
        return np.arctan2(y, x)


def make_ladder(cfg: dict) -> dict[str, object]:
    """Construct fresh readouts from the readouts section of the frozen config."""
    options = cfg["readouts"]
    harmonics_count = options["rigid_harmonics"]
    return {
        "rigid": RigidReadout(harmonics_count),
        "monotone": MonotoneReadout(options["monotone_knots"], harmonics_count),
        "knn": KNNReadout(options["knn_max_k"]),
        "affine": AffineReadout(options["affine_alpha"]),
    }


def winding_report(z: np.ndarray, theta: np.ndarray, n_bins: int = 36) -> dict:
    """Measure winding of the binwise mean code about the Taubin center.

    Parameters
    ----------
    z : (n, 2) array
        Codes in the same row order as theta.
    theta : (n,) array
        Paired head angles in radians, in arbitrary row order.
    n_bins : int
        Number of equal angular bins. Empty bins have no direction and are skipped.

    Returns
    -------
    dict
        `winding` is the signed turn count, or zero when `ambiguous` is true.
        `min_edge_radius_ratio` is the minimum distance from the center to
        the closed polygon of bin means, divided by the RMS radius of all
        codes. `min_radius_ratio` is an alias for the same value.
        `max_abs_increment` is the largest absolute wrapped step in radians,
        including the closing step. Fewer than three occupied bins, an edge
        closer than 0.05 RMS radii to the center, or a step within 0.05
        radians of a half-turn makes winding ambiguous. A collapsed code
        has ambiguous winding and zero for both ratios and the step.
    """
    z = _codes(z)
    theta = _angles(theta, len(z))
    if n_bins < 3:
        raise ValueError("winding requires at least three bins")
    if np.ptp(z, axis=0).max() <= 1e-12 * (np.abs(z).max() + 1):
        return {
            "winding": 0,
            "ambiguous": True,
            "min_edge_radius_ratio": 0.0,
            "min_radius_ratio": 0.0,
            "max_abs_increment": 0.0,
        }
    center, radius = taubin_circle(z)
    x, y = (z - center).T
    bins = np.floor((theta % _TAU) / _TAU * n_bins).astype(int) % n_bins
    counts = np.bincount(bins, minlength=n_bins)
    occupied = counts > 0
    sum_x = np.bincount(bins, weights=x, minlength=n_bins)
    sum_y = np.bincount(bins, weights=y, minlength=n_bins)
    means = (sum_x + 1j * sum_y)[occupied] / counts[occupied]
    edges = np.roll(means, -1) - means
    length_sq = np.abs(edges) ** 2
    # Clamp the center's projection to the segment. A repeated vertex
    # represents a point, so its projection stays at the starting vertex.
    fraction = np.divide(
        -(means.conj() * edges).real, length_sq,
        out=np.zeros_like(length_sq), where=length_sq > 0,
    )
    closest_points = means + np.clip(fraction, 0.0, 1.0) * edges
    min_ratio = float(np.abs(closest_points).min() / radius)

    angles = np.angle(means)
    steps = (np.diff(angles, append=angles[0]) + np.pi) % _TAU - np.pi
    max_step = float(np.abs(steps).max())
    tol = 0.05
    ambiguous = len(means) < 3 or min_ratio < tol or max_step >= np.pi - tol
    return {
        "winding": 0 if ambiguous else int(np.rint(steps.sum() / _TAU)),
        "ambiguous": bool(ambiguous),
        "min_edge_radius_ratio": min_ratio,
        "min_radius_ratio": min_ratio,
        "max_abs_increment": max_step,
    }


def winding_number(z: np.ndarray, theta: np.ndarray, n_bins: int = 36) -> int:
    """Return the signed turn count from winding_report, or zero when ambiguous."""
    return winding_report(z, theta, n_bins)["winding"]
