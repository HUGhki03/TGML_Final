"""Common geometry for the head-direction illustrations."""
from __future__ import annotations

from math import cos, sin, tau

import numpy as np

from video.overlay import Frame, GRID, colours, hd, mix, unit
from video.style import BACKGROUND, STAGE_3D, TEXT, TEXT_DIM


def straightening(data: dict, prefix: str = "") -> tuple:
    """Orient the display and map X2's curve to a circle of the same length.

    Returns
    -------
    code, curve, destination : arrays of shape (n, 2), (m, 2), (m, 2)
        Screen-oriented coordinates in the original code units. The rigid
        registration is for illustrating the beads only, never for scoring.
    theta, angles : (n_sectors,) arrays
        True head directions and aligned arc-length angles in radians.
    """
    cached = prefix + "_geometry"
    if cached not in data:
        curve = data[prefix + "curve"]
        center = curve.mean(axis=0)
        n = int(data["n_sectors"])
        theta = np.arange(n) * tau / n
        stride = len(curve) // n
        # A single orthogonal transform leaves all distances unchanged and
        # prevents an arbitrary rotation of the embedding dominating the morph.
        u, _, vh = np.linalg.svd((curve[::stride] - center).T @ unit(theta))
        rotation = u @ vh
        source = (curve - center) @ rotation
        code = (data[prefix + "code"] - center) @ rotation
        arc = data[prefix + "arc"] * tau
        signs = np.array([1, -1])
        delta = theta[:, None] - arc[::stride, None] * signs
        alignment = np.exp(1j * delta).sum(axis=0)
        i = np.abs(alignment).argmax()
        angle = arc * signs[i] + np.angle(alignment[i])
        destination = data[prefix + "length"] / tau * unit(angle)
        data[cached] = code, source, destination, theta, angle[::stride]
    return data[cached]


def compass(f: Frame, p: tuple, r: float, a: float = 1., color: str = GRID,
            minor: bool = True) -> None:
    """Reference ticks at equal angles in radians, starting at the right."""
    if a <= 0:
        return
    f.dot(p, r, color, a, 2)
    n = int(f.d["n_sectors"])
    stride = 5 if minor else 1
    for i, v in enumerate(unit(np.arange(n * stride) * tau / (n * stride))):
        major = (i % stride == 0)
        f.line(p + v * (r - (14 if major else 6)), p + v * r,
               TEXT_DIM if major else color, 3 if major else 2, a)


def beads(f: Frame, pts: np.ndarray, theta: np.ndarray, r: float, a: float) -> None:
    """Plot the twelve true-angle positions, including the angular origin."""
    for point, color in zip(pts, colours(theta), strict=True):
        f.dot(point, r + 3, BACKGROUND, a)
        f.dot(point, r, color, a)
        f.dot(point, r, TEXT, a, 1.8)


def errors(f: Frame, p: tuple, r: float, theta: np.ndarray, angles: np.ndarray,
           a: float, w: float = 7.) -> None:
    """Draw shortest signed arcs from equally spaced ticks to observed beads."""
    if a <= 0:
        return
    for start, stop, col in zip(theta, angles, colours(theta), strict=True):
        delta = np.angle(np.exp(1j * (stop - start)))
        arc = p + r * unit(start + np.linspace(0, delta * a, 32))
        f.path(arc, col, w, a)
        f.line(arc[0] - unit(start) * 8, arc[0] + unit(start) * 8, TEXT, 2.5, a)


def sweep(f: Frame, curve: np.ndarray, fraction: float, a: float, w: float = 6.) -> None:
    """Trace the parametric curve in head-angle order, never sort test rows."""
    if a <= 0:
        return
    n = len(curve)
    end = int(fraction * n)
    stride = max(1, n // 144)
    for i in range(0, end, stride):
        f.line(curve[i], curve[min(end, i + stride) % n], hd(i * tau / n), w, a)
    p = curve[end % n]
    f.halo(p, 45, hd(fraction * tau), .6 * a)
    f.dot(p, 9, TEXT, a)


def project(pca: np.ndarray, yaw: float, elevation: float) -> np.ndarray:
    """Project (n, 3) PC scores onto a camera plane with angles in radians."""
    x, y, z = pca.T
    right = x * cos(yaw) + y * sin(yaw)
    up = (y * cos(yaw) - x * sin(yaw)) * sin(elevation) + z * cos(elevation)
    return np.column_stack((right, -up))


def hook_view(pca: np.ndarray, u: float) -> np.ndarray:
    """Carry all (n, 3) scores from the outgoing camera into the PC1–2 plane.

    At u=0 these are the final pose, pivot and pixels per PC unit of Blender's
    hook. Both renditions use this projection across the cut. Positive PC2
    points up once the camera reaches the plane at u=1.
    """
    yaw = .28
    view = project(pca, yaw * (1 - u), mix(1.08, tau / 4, u))
    pivot = np.array([.55 - 1.1 * yaw + .9 * yaw ** 2, -.27 + 1.9 * yaw])
    # Blender's focus is 38 px above the stage centre to clear its labels.
    origin = np.mean(np.reshape(STAGE_3D, (2, 2)), axis=0) - (0., 38.)
    scale = mix(74., 728 / np.ptp(view, axis=0).max(), u)
    pan = mix(pivot, (view.max(0) + view.min(0)) * .5, u)
    return (view - pan) * scale + mix(origin, np.array([960, 503]), u)


def clip_frame(data: dict, seconds: float) -> tuple:
    """Interpolate consecutive clip windows and take the short angular path."""
    t = seconds / float(data["bin_s"])
    rows = data["clip"]
    i = int(t) % len(rows)
    j = (i + 1) % len(rows)
    fraction = t % 1.
    angles = data["theta0"][rows]
    step = np.angle(np.exp(1j * (angles[j] - angles[i])))
    counts = mix(data["counts"][i].astype(float), data["counts"][j], fraction)
    return angles[i] + step * fraction, counts, rows[i], rows[j], fraction
