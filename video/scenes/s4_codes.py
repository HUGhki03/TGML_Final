"""Two held-out code clouds on one training clock."""

from math import sin, tau

import numpy as np

from video.overlay import Frame, GRID, colours, ease, hd, mix
from video.style import ACCENT, ARM, BACKGROUND, PANEL, TEXT


def _locations(series, idx, fraction, center):
    # Use a single scale for both coordinates, keeping outliers in view.
    z = mix(series[idx], series[idx + 1], fraction)
    lo, hi = z.min(axis=0), z.max(axis=0)
    extent = np.maximum(hi - lo, 1e-12)
    scale = min(770 / extent[0], 552 / extent[1])
    return (z - (lo + hi) / 2) * scale * (1, -1) + center


def _crossing(f, points, center, pulse):
    # The crossing moves during training. The 0° and 120° colours locate
    # the two branches for annotation only. Neither was used to fit the AE.
    n = int(f.d["n_sectors"])
    sector = np.rint(f.d["theta0"] * n / tau) % n
    p = .5 * (np.median(points[sector == 0], axis=0)
              + np.median(points[sector == n // 3], axis=0))
    radius = 56 + 7 * pulse
    anchor = center + (-280, -240)
    ray = anchor - p
    tip = p + (radius + 9) * ray / np.linalg.norm(ray)
    f.halo(p, 116, TEXT, .08 + .15 * pulse)
    for ink, width in ((BACKGROUND, 12), (TEXT, 5)):
        f.arrow(anchor, tip, ink, width + 1)
        f.dot(p, radius, ink, w=width)


def _sweep(f, points, center, _pulse):
    # Trace the mean *positions* of consecutive angular bins on this
    # snapshot. Never put the final fitted curve on a still-changing cloud.
    n = 3 * int(f.d["n_sectors"])
    sector = np.rint(f.d["theta0"] * n / tau).astype(int) % n
    bins = np.bincount(sector, minlength=n)
    trace = np.column_stack([np.bincount(sector, v) / bins for v in points.T])
    # Round the corners of the display stroke between adjacent bins.
    for _ in range(2):
        step = (np.roll(trace, -1, axis=0) - trace) / 4
        trace = np.stack((trace - np.roll(step, 1, axis=0), trace + step), axis=1)
        trace = trace.reshape(-1, 2)
    n = len(trace)
    phase = f.phase(2)
    progress = n * mix(phase, ease(phase), .45)
    end = int(progress)
    head = mix(trace[end % n], trace[(end + 1) % n], progress % 1)
    path = np.vstack((trace[:end + 1], head))
    f.path(path, BACKGROUND, 14, .9)
    for j, (p, q) in enumerate(zip(path[:-1], path[1:], strict=True)):
        f.line(p, q, hd((j + .5) * tau / n), 7)
    if phase < 1:
        f.halo(path[-1], 50, TEXT, .75)
        f.dot(path[-1], 14, BACKGROUND)
        f.dot(path[-1], 10, hd(tau * progress / n))

    # The nearest outlier comes within 57 px here during training.
    p = center + (-32, 48)
    for offset in (0., .5):
        ripple = ((f.t - f.at(2)) / 1.6 + offset) % 1
        f.dot(p, 14 + 32 * ripple, TEXT, .92 * (1 - ripple), w=3)


def draw(f: Frame) -> None:
    """Keep both (n, 2) arrays in test-row order across the entire scene."""
    times = f.d["steps"]
    # The three sentences end at steps 60, 150 and the final cached step.
    step = 60 * f.phase(0) + 90 * f.phase(1) + (times[-1] - 150) * f.phase(2)
    i = min(len(times) - 2, np.searchsorted(times, step, side="right") - 1)
    u = (step - times[i]) / (times[i + 1] - times[i])
    fraction = mix(u, ease(u), .3)
    rgb = colours(f.d["theta0"])
    for panel, arm in enumerate(("ae", "grae")):
        x = 510 + panel * 900
        center = np.array([x, 521])
        box = (x - 429, 145, x + 429, 833)
        active = f.t >= f.at(panel + 1)
        f.rect(box, PANEL, 26)
        f.rect(box, ARM[arm], 26, .85 if active else .38, 3)
        f.item(panel, x, 198, 54, TEXT, align="center", bold=True)
        points = _locations(f.d[arm], i, fraction, center)
        f.points(points, rgb, 5., .83)
        if active:
            pulse = .5 + .5 * sin(tau * (f.t - f.at(panel + 1)) / 1.6)
            (_crossing if panel == 0 else _sweep)(f, points, center, pulse)

    # Keep the shared storyboard immutable while changing the numerator.
    prefix, total = f.items[2].rsplit(" ", 1)
    f.items = f.items.copy()
    f.items[2] = f"{prefix} {round(step)} / {total}"
    f.item(2, 83, 883, 50, ACCENT, bold=True)
    f.line((472, 883), (1827, 883), GRID, 8)
    x = mix(472, 1827, step / times[-1])
    f.line((472, 883), (x, 883), ACCENT, 8)
    f.dot((x, 883), 11, ACCENT)
