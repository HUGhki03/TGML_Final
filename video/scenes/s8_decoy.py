"""Two competing circles, matched GRAE fits and the measured dose response."""
from math import ceil, cos, sin, tau

import numpy as np

from video.overlay import Frame, GRID, colours, fit_points, measure, mix
from video.style import ACCENT, BACKGROUND, GOOD, PANEL, TEXT, TEXT_DIM

HEAD = "#69BFF5"
DECOY = "#FF879C"


def _on_loop(points, phase):
    """Move continuously between vertices of a closed projected loop."""
    index = phase * (len(points) - 1)
    j = min(int(index), len(points) - 2)
    return mix(points[j], points[j + 1], index - j)


def _plane(f, loops, t):
    """Project each loop into the same planar slot while its rival retreats."""
    left, right = 639, 1281
    top, bottom = 686, 911
    f.path([(left + 92, top), (right - 92, top), (right, bottom), (left, bottom)], PANEL, 0)
    for u in np.linspace(0, 1, 9):
        x = mix(left, right, u)
        f.line((mix(left + 92, right - 92, u), top), (x, bottom), GRID, 2)
    for u in np.linspace(0, 1, 7):
        y = mix(top, bottom, u)
        f.line((left + (1 - u) * 92, y), (right - (1 - u) * 92, y), GRID, 2)

    phi = np.linspace(0, tau, 129)
    orbit = np.column_stack((np.cos(phi), .415 * np.sin(phi)))
    f.path(orbit * 184 + (960, 791), TEXT_DIM, 3, .46)
    # Leave the plane briefly vacant between the two projections. The pulse
    # travelling along each feed carries the hue of the corresponding loop.
    blue = f.cue(0, .16, .33) - f.cue(0, .48, .60)
    rose = f.cue(0, .60, .79)
    for (loop, color, phase), home, amount, side in zip(
            loops, (416, 1504), (blue, rose), (-1, 1), strict=True):
        center = (mix(home, 960, amount), 791)
        radius = mix(92, 184, amount)
        anchor = loop[(side * loop[:, 0]).argmax()]
        feed = np.array([home + side * 92, 791])
        end = np.array([center[0] + side * radius, 791])
        f.path([anchor, feed, end], color, 3, .45)
        f.line((home - side * 92, 791), (960 + side * 184, 791),
               color, 3, .27 * (1 - amount))
        progress = (t * 2) % 1
        q = (mix(anchor, feed, progress / .63) if progress < .63
             else mix(feed, end, (progress - .63) / .37))
        f.halo(q, 22, color, .65)
        f.dot(q, 6, color)
        points = orbit * radius + center
        f.halo(center, 172, color, .17 * amount)
        f.path(points, BACKGROUND, 13, .8)
        f.path(points, color, 6 + 3 * amount, .53 + .47 * amount)
        f.dot(_on_loop(points, phase), 9, TEXT, .51 + .49 * amount)


def _torus(f):
    """Keep both leaders attached to their respective projected loops."""
    t = f.progress(0, f.at(1))
    pitch = 1.13 + .055 * cos(tau * t)
    yaw = .77 * t
    center = np.array([960., 399.])

    def project(u, v):
        radius = 318 + 102 * np.cos(v)
        x = radius * np.cos(u + yaw)
        y = radius * np.sin(u + yaw)
        z = 102 * np.sin(v)
        return np.stack(np.broadcast_arrays(x, y * cos(pitch) - z * sin(pitch),
                                            y * sin(pitch) + z * cos(pitch)), axis=-1)

    f.halo(center, 500, "#28527F", .27)
    u, v = np.meshgrid(np.linspace(0, tau, 53), np.linspace(0, tau, 25))
    grid = project(u, v)
    tiles = np.stack((grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]), 2)
    tiles = tiles.reshape(-1, 4, 3)
    for tile in tiles[tiles[:, :, 2].mean(1).argsort()]:
        shape = tile[:, :2] + center
        f.path(shape, PANEL, 0)
        f.path(shape, "#5980A6", 1.6, .59 + tile[:, 2].mean() / 1160, closed=True)

    # The two colours distinguish coordinates, not values of the HD colour map.
    phi = np.linspace(0, tau, 181)
    big = project(phi - yaw, 0.)[:, :2] + center
    small = project(.36 + .43 * t - yaw, phi)[:, :2] + center
    loops = ((big, HEAD, t), (small, DECOY, (.45 - 1.5 * t) % 1))
    for loop, color, phase in loops:
        f.path(loop, BACKGROUND, 16)
        f.path(loop, color, 9)
        point = _on_loop(loop, phase)
        f.halo(point, 49, color, .9)
        f.dot(point, 11, TEXT)
    for anchor, elbow, end, color in (
        (big[111], (404, 256), (164, 256), HEAD),
        (small[small[:, 0].argmax()], (1450, 455), (1756, 455), DECOY),
    ):
        f.path([anchor, elbow, end], BACKGROUND, 9)
        f.path([anchor, elbow, end], color, 4)
        f.dot(anchor, 10, color)
        f.dot(anchor, 5, TEXT)
    f.item(0, 167, 202, 64, HEAD, bold=True)
    f.item(1, 1752, 401, 61, DECOY, align="right", bold=True)
    _plane(f, loops, t)


def _scatter(f, j, u):
    d = f.d
    errors = mix(d["fit_errors"][j], d["fit_errors"][j + 1], u)
    x, y = errors.T
    # During travel change hue exactly at equality. At each measured dose
    # use H4's matched-window classification for each registered fit.
    below = d["following"][j + int(u)] if u in (0., 1.) else y < x
    # Both axes stay fixed during motion. The first zoom, at 24 copies,
    # leaves room for all 20 fits on the final crossing at larger scale.
    focus = f.cue(2, .41, .49)
    lo, hi = mix(0., 20., focus), mix(100., 60., focus)
    zoom = f.cue(2, .62, .71)
    lo, hi = mix(lo, 30., zoom), mix(hi, 50., zoom)
    if errors.min() < lo or errors.max() > hi:
        raise ValueError("A registered fit falls outside the scatter axes")
    left, bottom, span = 206, 691, 446
    right, top = left + span, bottom - span
    scale = span / (hi - lo)
    f.rect((80, 138, 703, 821), PANEL, 24)
    f.text("error vs decoy (°)", 415, 182, 48, DECOY, align="center", bold=True)
    f.text("error vs head (°)", 415, 784, 48, HEAD, align="center", bold=True)
    f.path([(left, bottom), (right, top), (right, bottom)], DECOY, 0, .11)
    f.path([(left, bottom), (right, top), (left, top)], HEAD, 0, .065)
    stride = 20 if hi - lo > 60 else (10 if hi - lo > 30 else 5)
    for value in np.arange(ceil(lo / stride) * stride, hi + 1e-9, stride):
        offset = (value - lo) * scale
        xx, yy = left + offset, bottom - offset
        f.line((left, yy), (right, yy), GRID)
        f.line((xx, bottom), (xx, top), GRID)
        f.tick(f"{value:g}", left - 19, yy, 48, TEXT_DIM, align="right")
        f.tick(f"{value:g}", xx, 730, 48, TEXT_DIM, align="center")
    f.path([(left, top), (left, bottom), (right, bottom)], TEXT_DIM, 2)
    f.line((left, bottom), (right, top), TEXT, 3.5, .85)
    for xx, yy, follows in zip(x, y, below, strict=True):
        p = left + (xx - lo) * scale, bottom - (yy - lo) * scale
        f.dot(p, 8, BACKGROUND, .85)
        f.dot(p, 6.5, DECOY if follows else HEAD)
    # The two colourings use the first fold and archived display seed.
    # Wait for the 24-copy zoom to separate the otherwise overlapping fits.
    if "seed" in d and j == 2:
        i, = np.flatnonzero((d["fit_keys"] == (0, int(d["seed"]))).all(axis=1))
        p = left + (x[i] - lo) * scale, bottom - (y[i] - lo) * scale
        # Pulse the outline, keeping the fit on its measured coordinates.
        pulse = zoom * (.5 - .5 * cos(tau * f.t / 1.8))
        f.dot(p, 12 + 7 * pulse, TEXT, f.cue(2, .49, .51), w=3)
    return int(below.sum())


def _codes(f, j, u):
    """Preserve row identity and scale across both colourings of one code."""
    d = f.d
    z = mix(d["decoy"][j], d["decoy"][j + 1], u)
    points = fit_points(z, (0, 510), 500)
    for i, cx, key, color in ((4, 995, "tracked", HEAD), (5, 1564, "delayed", DECOY)):
        f.rect((cx - 275, 138, cx + 275, 821), PANEL, 24)
        f.item(i, cx, 185, 55, color, align="center", bold=True)
        f.points(points + (cx, 0), colours(d[key]), 4.1, .83)


def _dose(f):
    # Each rest corresponds to a measured dose. Interpolate the same fit
    # keys and held-out row indices in all three views on the same clock.
    doses = f.d["doses"]
    motion = f.cue(2, .08, .19) + f.cue(2, .29, .40) + f.cue(2, .50, .61)
    j = min(int(motion), len(doses) - 2)
    u = motion - j
    k = mix(doses[j], doses[j + 1], u)
    count = _scatter(f, j, u)
    _codes(f, j, u)
    f.text("decoy copies", 87, 873, 49, TEXT_DIM, bold=True)
    left, right = 473, 1785
    f.line((left, 855), (right, 855), GRID, 9)
    f.line((left, 855), (mix(left, right, k / doses[-1]), 855), DECOY, 9)
    for dose in doses:
        x = mix(left, right, dose / doses[-1])
        lit = dose <= k
        f.dot((x, 855), 11, DECOY if lit else TEXT_DIM)
        f.tick(str(dose), x, 899, 48, TEXT if lit else TEXT_DIM, align="center", bold=lit)
    if k == doses[-1]:
        if count != f.d["following"][-1].sum():
            raise ValueError("Unexpected number of GRAE fits below the diagonal")
        # Place the share in the region whose points it counts, away from
        # both single-fit views and clear of every dot throughout the zoom.
        a = f.cue(2, .663, .72)
        f.rect((455, 600, 646, 679), PANEL, 15, .83 * a)
        f.item(3, 551, 641, 82, DECOY, align="center", bold=True, a=a)


# Kokoro cue 3: "half", "seven", the pause after "seven degrees", and
# "twenty-four". The intermediate dose is not spoken. Its point belongs
# in that pause, after the estimate for the preceding dose has been heard.
_ONSETS = (.31, .615, .73, .875)


def _estimate(f, x, ys, color, a, *, control=False, scrambled=False):
    mid, lo, hi = ys
    if control:
        pulse = f.cue(1, 0, .5)
        if 0 < pulse < 1:
            f.dot((x, mid), mix(26, 37, pulse), ACCENT, 4 * pulse * (1 - pulse), 4)
        f.rect((x - 18, mid - 18, x + 18, mid + 18), color, 3, a)
    elif scrambled:
        f.path([(x - 17, mid), (x, mid - 17), (x + 17, mid), (x, mid + 17)], color, 0, a)
    else:
        f.dot((x, mid), 15, BACKGROUND, a)
        f.dot((x, mid), 12, color, a)
    # Preserve the measured endpoints even when the interval is shorter
    # than the marker diameter. Keylines separate the caps from the fill.
    short = abs(hi - lo) < 10
    cap = 10 if short else 14
    for ink, width in ((BACKGROUND, 4 if short else 6), (TEXT, 2 if short else 3)):
        f.line((x, lo), (x, hi), ink, width, a)
        for yy in (lo, hi):
            f.line((x - cap, yy), (x + cap, yy), ink, width, a)


def _chart(f):
    rows = f.d["titration"]
    doses = f.d["doses"]
    margin = float(f.d["margin_deg"])
    ceiling = margin * ceil(rows[:, 4].max() / margin)
    control = f.t < f.at(2)
    # Keep the untuned condition off the copy axis. It is a different
    # manipulation, not another decoy dose between the first two measures.
    left, right, top, bottom = (756 if control else 399), 1660, 251, 766

    def y(value):
        return bottom - (bottom - top) * value / ceiling

    x = left + (right - left) * doses / doses[-1]
    f.rect((80, 139, 1840, 921), PANEL, 24)
    f.text("benefit of labels (°)", 125, 185, 51, bold=True)
    if control:
        f.rect((222, 229, 649, 806), HEAD, 16, .09)
    for value in np.arange(0, ceiling + margin / 2, margin):
        yy = y(value)
        marked = value == margin
        f.tick(f"{value:g}°", 195, yy, 48, ACCENT if marked else TEXT_DIM,
               align="right", bold=marked)
        if marked:
            for start in range(222, 1780, 38):
                f.line((start, yy), (start + 19, yy), ACCENT, 4, .87)
        else:
            f.line((222, yy), (1780, yy), GRID)
    for xx, dose in zip(x, doses, strict=True):
        f.line((xx, top), (xx, bottom), GRID, 2, .65)
        f.line((xx, bottom), (xx, bottom + 11), TEXT_DIM)
        f.tick(str(dose), xx, 812, 48, align="center")
    f.text("decoy copies", (left + right) / 2, 875, 50, TEXT_DIM, align="center")

    if control:
        alpha = .55 + .45 * f.cue(1, 0, .13)
        _estimate(f, 435, y(rows[-2, 2:5]), HEAD, alpha, control=True)
        f.item(2, 435, 630, 53, HEAD, align="center", bold=True, a=alpha)
        return

    # Highlight the starting dose while the voice introduces the comparison.
    # Draw no estimate or segment until its second coordinate is spoken.
    focus = f.cue(3, 0, .095) - f.cue(3, .31, .38)
    f.rect((x[0] - 41, top, x[0] + 41, bottom), ACCENT, 12, .055 * focus)
    f.rect((x[0] - 41, 782, x[0] + 41, 842), ACCENT, 18, .18 * focus)
    for i, start in enumerate(_ONSETS):
        if f.t < f.at(3, start):
            break
        if i > 0:
            f.line((x[i - 1], y(rows[i - 1, 2])), (x[i], y(rows[i, 2])), GOOD, 7,
                   f.cue(3, start, start + .055))
    for i, start in enumerate(_ONSETS):
        if f.t < f.at(3, start):
            break
        alpha = .55 + .45 * f.cue(3, start, start + .04)
        ys = y(rows[i, 2:5])
        _estimate(f, x[i], ys, GOOD, alpha)
        label = f"{rows[i, 2]:.1f}°"
        tx, ty = x[i] - 28, ys[2] - 37
        f.rect((tx - measure(label, 51, True) - 11, ty - 26, tx + 7, ty + 26),
               PANEL, 8, alpha)
        f.text(label, tx, ty, 51, GOOD, align="right", bold=True, a=alpha)

    if f.t >= f.at(4):
        # Match both conditions at the same copy count. The bracket is a
        # comparison of the estimates, not a third uncertainty interval.
        ys = y(rows[-1, 2:5])
        _estimate(f, right, ys, DECOY, f.cue(4, .01, .09), scrambled=True)
        f.item(6, right - 31, ys[2] - 23, 51, DECOY, align="right", bold=True,
               a=f.cue(4, .385, .414))
        u = f.cue(4, .505, .79)
        end = y(rows[len(doses) - 1, 2])
        xx = right + 97
        f.line((right + 29, ys[0]), (xx, ys[0]), DECOY, 5, u)
        f.line((xx, ys[0]), (xx, mix(ys[0], end, u)), DECOY, 5, u)
        f.line((xx, end), (right + 29, end), DECOY, 5, f.cue(4, .77, .81))


def draw(f: Frame) -> None:
    """Show the two coordinates, control, matched fits and measured benefits."""
    if f.t < f.at(1):
        _torus(f)
    elif f.at(2) <= f.t < f.at(3):
        _dose(f)
    else:
        _chart(f)
