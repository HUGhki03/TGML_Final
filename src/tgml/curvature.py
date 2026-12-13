"""Exploratory, post hoc Fourier curve geometry, added 2026-12-12 after registered results."""

import numpy as np

from tgml.decoders import harmonics


_TAU = 2 * np.pi
_MIN_SPEED_RATIO = 1e-12


def _differentiate(coefs):
    """Return coefficients of the derivative with respect to radians."""
    orders = np.arange(1, len(coefs) // 2 + 1)[:, None]
    derivative = np.zeros_like(coefs)
    derivative[1::2] = orders * coefs[2::2]
    derivative[2::2] = -orders * coefs[1::2]
    return derivative


def _det(a, b):
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def fourier_curve_geometry(
    coefs: np.ndarray, n_sectors: int = 12, n_grid: int = 4320,
) -> dict:
    """Measure one regular closed curve, keeping the parameter origin fixed.

    Parameters
    ----------
    coefs : (2K+1, d) array
        Real coefficients in the column order of tgml.decoders.harmonics,
        in code or square-root-count units, with d >= 2.
    n_sectors : int
        Number of equal angular sectors starting at zero radians.
    n_grid : int
        Number of cyclic grid cells, a positive multiple of n_sectors.

    Returns
    -------
    dict
        Length in input units, (n_sectors,) arc shares, total absolute
        curvature in turns, maximum tangent step in radians and minimum
        speed relative to the mean. Node arrays (n_grid,) give angles in
        radians, speed per radian and curvature in inverse input units.
        In 2-D curvature is signed and the result also includes signed area,
        isoperimetric quotient, turning number, (n_sectors,) signed sector
        turns and arc-weighted curvature CV (None for absolute turning below
        half a turn). These planar fields are None in higher dimensions.
    """
    if (any(not isinstance(n, (int, np.integer)) or n <= 0 for n in (n_grid, n_sectors))
            or n_grid % n_sectors):
        raise ValueError("n_grid must be a positive multiple of positive n_sectors")
    if np.iscomplexobj(coefs):
        raise ValueError("Fourier coefficients must be real")
    coefs = np.asarray(coefs, dtype=float)
    if (coefs.ndim != 2 or coefs.shape[1] < 2 or len(coefs) % 2 != 1
            or not np.isfinite(coefs).all()):
        raise ValueError("expected finite (2K+1, d) coefficients with d >= 2")

    step = _TAU / n_grid
    theta = step * np.arange(n_grid)
    basis = harmonics(theta, len(coefs) // 2)
    first = _differentiate(coefs)
    velocity = basis @ first
    acceleration = basis @ _differentiate(first)
    speed = np.linalg.norm(velocity, axis=1)
    mean_speed = speed.mean()
    if not np.isfinite(mean_speed) or mean_speed == 0:
        raise ValueError("curve must have finite positive length")
    ratio = float(speed.min() / mean_speed)
    if ratio < _MIN_SPEED_RATIO:
        raise ValueError(f"singular tangent at grid node, minimum speed ratio {ratio:g}")

    # Boundary nodes contribute half their weight to each adjacent sector.
    lengths = (speed + np.roll(speed, -1)) * (step / 2)
    length = float(lengths.sum())
    arc_share = lengths.reshape(n_sectors, -1).sum(axis=1) / length
    tangent = velocity / speed[:, None]
    following = np.roll(tangent, -1, axis=0)
    area = quotient = turning = sector_turning = cv = None
    if coefs.shape[1] == 2:
        # atan2(det, dot) wraps the tangent change even across the branch cut.
        angles = np.arctan2(_det(tangent, following), (tangent * following).sum(axis=1))
        sector_turning = angles.reshape(n_sectors, -1).sum(axis=1) / _TAU
        turning = float(angles.sum() / _TAU)
        k = np.arange(1, len(coefs) // 2 + 1)
        area = float(np.pi * (k @ _det(coefs[1::2], coefs[2::2])))
        quotient = 4 * np.pi * abs(area) / length**2
        curvature = _det(velocity, acceleration) / speed**3
        if abs(turning) >= 0.5:
            # Cyclic trapezoid weights for a whole-curve integral are node speeds.
            mean = np.average(curvature, weights=speed)
            variance = np.average((curvature - mean)**2, weights=speed)
            cv = float(np.sqrt(variance) / abs(mean))
    else:
        # The half-angle formula remains accurate for nearly parallel tangents.
        angles = 2 * np.arctan2(np.linalg.norm(following - tangent, axis=1),
                                np.linalg.norm(following + tangent, axis=1))
        parallel = (acceleration * tangent).sum(axis=1, keepdims=True)
        curvature = np.linalg.norm(acceleration - parallel * tangent, axis=1) / speed**2

    return dict(length=length, arc_share=arc_share, theta_grid=theta, speed=speed,
                curvature=curvature, total_abs_curvature=float(np.abs(angles).sum() / _TAU),
                max_step_rad=float(np.abs(angles).max()), min_speed_ratio=ratio,
                turning_number=turning, sector_turning=sector_turning, signed_area=area,
                isoperimetric_quotient=quotient, curvature_cv=cv)
