"""Geometry and caption clocks shared by the two Python environments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from video.timing import FPS, SceneTiming

TAU = 2 * np.pi


def unit_xy(theta: np.ndarray | float) -> np.ndarray:
    """Return unit vectors (..., 2) for angles in radians."""
    return np.stack((np.cos(theta), np.sin(theta)), axis=-1)


def arc_map(speed: np.ndarray, n_beads: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Straighten the X2 conditional mean, preserving length and parameter origin.

    Parameters
    ----------
    speed : (n,) array
        X2 speed at uniform periodic nodes in code units per radian.
    n_beads : int
        Number of equally spaced *parameter* angles for the rigid alignment.

    Returns
    -------
    angles : (n,) array
        Unwrapped circle coordinates in radians, including sign and phase.
    circle : (n, 2) array
        Destination of every node in the original code units, about zero.
    """
    speed = np.asarray(speed, dtype=float)
    if (speed.ndim != 1 or not len(speed) or n_beads < 3 or len(speed) % n_beads
            or not np.isfinite(speed).all() or np.any(speed <= 0)):
        raise ValueError("Expected positive periodic speeds on a multiple of the bead count")
    # The edge straddling zero contributes to the denominator, just as it
    # does in tgml.curvature.fourier_curve_geometry's periodic quadrature.
    edges = (speed + np.roll(speed, -1)) * (np.pi / len(speed))
    length = edges.sum()
    phase = TAU * np.r_[0.0, np.cumsum(edges[:-1])] / length
    ticks = np.arange(n_beads) * TAU / n_beads
    beads = phase[::len(speed) // n_beads]
    # Same circular loss as RigidReadout.fit, here on twelve illustrative
    # landmarks of the post-hoc curve, never used to score a model.
    signs = np.array([1, -1])
    offsets = ticks[:, None] - signs * beads[:, None]
    resultant = np.exp(1j * offsets).sum(axis=0)
    best = np.argmax(np.abs(resultant))
    angles = np.angle(resultant[best]) + signs[best] * phase
    return angles, (length / TAU) * unit_xy(angles)


def sample_clip(data: Mapping, seconds: np.ndarray | float) -> tuple[np.ndarray, ...]:
    """Sample the looping clip, interpolating only between adjacent instants.

    Returns angle in radians, counts (..., units), and PC positions (..., 3).
    The last window joins the first across one bin on the same clock.
    """
    rows = data["clip_idx"]
    sample = np.asarray(seconds) / float(data["bin_s"])
    base = np.floor(sample)
    a = base.astype(int) % len(rows)
    b = (a + 1) % len(rows)
    fraction = sample - base
    theta = data["pca_theta"]
    start = theta[rows[a]]
    step = (theta[rows[b]] - start + np.pi) % TAU - np.pi
    count = data["clip_counts"]
    state = data["pca"]
    w = fraction[..., None]
    return ((start + fraction * step) % TAU, count[a] * (1 - w) + count[b] * w,
            state[rows[a]] * (1 - w) + state[rows[b]] * w)


def preview_indices(n_frames: int, count: int) -> np.ndarray:
    """Return evenly spaced, zero-based frame numbers including both ends."""
    if not 1 <= count <= n_frames:
        raise ValueError("Preview count must be between 1 and the scene length")
    return np.linspace(0, n_frames - 1, count).round().astype(int)


def ease(value: float, start: float = 0, end: float = 1) -> float:
    """Cubic easing with a stationary camera at both ends of a move."""
    x = min(1.0, max(0.0, (value - start) / (end - start)))
    return x * x * (3 - 2 * x)


def interval(scene: SceneTiming, frame: int, index: int) -> float:
    """Fraction of caption plus pause elapsed, bounded to [0, 1]."""
    start = scene.local(index)[0]
    stop = (scene.local(index + 1)[0] if index + 1 < len(scene.captions)
            else scene.local(index)[1])
    return min(1.0, max(0.0, (frame / FPS - start) / (stop - start)))


def _sweep(t: float) -> float:
    # Almost uniform in theta so even the fastest stretches of c(theta)
    # are easy to follow. Ease only the launch and landing.
    ramp = 0.09
    if t < ramp:
        return t**2 / (2 * ramp * (1 - ramp))
    if t > 1 - ramp:
        return 1 - (1 - t)**2 / (2 * ramp * (1 - ramp))
    return (t - ramp / 2) / (1 - ramp)


@dataclass(frozen=True)
class Hook:
    arena: float
    units: float
    cloud: float
    intro: float
    pair: float
    stack: float
    finale: float


def hook_cues(scene: SceneTiming, frame: int) -> Hook:
    """Drive the title, head, units, and PC views by local caption starts."""
    intro, pair, stack, finale = (
        ease(interval(scene, frame, i), 0, stop)
        for i, stop in enumerate((0.22, 0.28, 0.24, 0.53)))
    return Hook(intro * (1 - finale), pair * (1 - finale), 1 - intro + stack,
                intro, pair, stack, finale)


@dataclass(frozen=True)
class Main:
    arrival: float
    sweep: float
    marker: float
    beads: float
    straight: float
    errors: float
    swap: float
    sym_straight: float
    sym_errors: float
    comparison: float


def main_cues(scene: SceneTiming, frame: int) -> Main:
    """Key both length-preserving morphs to narration, including the pauses."""
    sweep, real, swap, end = (interval(scene, frame, i) for i in (2, 3, 5, 6))
    return Main(
        arrival=ease(frame / FPS, 0, scene.local(2)[0]),
        sweep=_sweep(sweep),
        marker=ease(sweep, 0, 0.07) * (1 - ease(real, 0, 0.055)),
        beads=ease(real, 0, 0.17),
        straight=ease(real, 0.32, 0.78),
        errors=ease(real, 0.73, 0.98),
        swap=ease(swap, 0.08, 0.36),
        sym_straight=ease(swap, 0.53, 0.85),
        sym_errors=ease(swap, 0.80, 0.97),
        comparison=ease(end, 0.02, 0.53),
    )
