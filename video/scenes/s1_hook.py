"""Tracked head, spiking population and a moving held-out PCA state."""
from math import sin, tau
import numpy as np

from video.compose import caption_parts
from video.overlay import Frame, GRID, colours, ease, hd, mix, unit
from video.scenes.rings import clip_frame, compass, hook_view, project
from video.style import ACCENT, BACKGROUND, PANEL, TEXT, TEXT_COLUMN, TEXT_DIM, WIDTH


def _head(f, angle, p, radius, alpha, seconds):
    if alpha <= 0:
        return
    f.halo(p, radius * 1.35, hd(angle), .13 * alpha)
    compass(f, p, radius, alpha)
    f.dot(p, radius * .70, GRID, alpha * .65, 2)
    for k in range(1, 19):
        past = clip_frame(f.d, max(0, seconds - k * float(f.d["bin_s"]) / 4))[0]
        f.dot(p + unit(past) * radius * .83, 7, hd(past), (1 - k / 19) * alpha)
    q = p + unit(angle) * radius * .84
    f.arrow(p, q, hd(angle), radius * .065, alpha)
    f.dot(p, radius * .07, TEXT, alpha)


def _bar_tracks(theta, counts):
    """Offset coincident bars radially, leaving every preferred angle intact."""
    # Allocate just enough room for each unit's peak and a gap. All 31 bars
    # retain a common linear spikes-to-length scale throughout the clip.
    peak = counts.max(0)
    offsets = np.zeros(len(theta))
    for i, angle in enumerate(theta):
        near = np.abs(np.angle(np.exp(1j * (angle - theta[:i])))) < .11
        if near.any():
            offsets[i] = np.max((offsets[:i] + peak[:i])[near]) + .15 * peak.max()
    scale = .65 / (offsets + peak).max()
    return .32 + offsets * scale, scale


def _spikes(f, counts, p, radius, alpha):
    if alpha <= 0:
        return
    if "_tracks" not in f.d:
        f.d["_tracks"] = _bar_tracks(f.d["preferred"], f.d["counts"])
    bases, scale = f.d["_tracks"]
    for distance in [.32 * radius, .66 * radius, radius]:
        f.dot(p, distance, GRID, .7 * alpha, 1.8)
    for vec, col, count, base in zip(unit(f.d["preferred"]), colours(f.d["preferred"]),
                                     counts, bases, strict=True):
        start = p + radius * base * vec
        end = start + vec * radius * scale * count
        light = min(1., count / 3.)
        f.line(start, p + radius * vec, GRID, 2, .55 * alpha)
        f.dot(start, radius * .017, col, .51 * alpha)
        f.line(start, end, col, radius * .032, alpha * (.55 + .45 * light))
        f.halo(end, radius * .13, col, alpha * light)
        f.dot(end, radius * .017, TEXT, alpha * light)


def _stage(f):
    d = f.d
    seconds = max(0., f.t - f.at(0))
    angle, counts, i, j, w = clip_frame(d, seconds)
    head = f.cue(0, 0, .26)
    burst = f.cue(1, 0, .40)
    return_ring = f.cue(2, 0, .26)
    finish = f.cue(3, .16, .57)
    alpha = 1 - head + f.cue(2, .24, .39)
    # Separate the head and spikes before pulling back to the full population.
    pair = 1 - f.cue(3, 0., .21)
    y = mix(498, 500, return_ring)
    x = mix(mix(648, 354, burst), 215, return_ring)
    size = mix(mix(285, 210, burst), 116, return_ring)
    _head(f, angle, np.array([x, y]), size, head * pair ** 2, seconds)
    _spikes(f, counts, np.array([mix(904, 530, return_ring), y]),
            mix(232, 145, return_ring), f.cue(1, .26, .52) * pair ** 2)
    if alpha <= 0:
        return
    u = f.t / f.scene.duration
    view = project(d["pca"], -.36 + .39 * sin(tau * u), 1.12 + .16 * sin(2 * tau * u))
    expand = 1 - return_ring + finish
    center = np.array([mix(971, 660, expand), 494])
    # The camera scale is common to both axes and never discards PC outliers.
    size = mix(485, 695, expand)
    pts = (view - (view.max(0) + view.min(0)) / 2) * size / np.ptp(view, axis=0).max() + center
    if finish > 0:
        pts = mix(pts, hook_view(d["pca"], 0.), finish)
    f.halo(center, size * .56, "#326797", .21 * alpha)
    f.points(pts, colours(d["theta0"]), mix(3.8, 5.3, expand), .80 * alpha)
    current = mix(pts[i], pts[j], w)
    f.halo(current, 56, hd(angle), alpha)
    f.dot(current, 17, BACKGROUND, alpha)
    f.dot(current, 13, hd(angle), alpha)
    f.dot(current, 16, TEXT, alpha, 4)


def _tracked_key(f, seconds, alpha):
    """Follow the same interpolated direction as the needle in the plate."""
    if alpha <= 0:
        return
    center = np.array([1550., 515.])
    radius = 170.
    angle = clip_frame(f.d, seconds)[0]
    tip = center + radius * unit(angle)
    tint = hd(angle)
    f.wheel(center, radius, 50, a=alpha, direction=False)
    f.halo(tip, 56, tint, .85 * alpha)
    f.dot(tip, 24, BACKGROUND, alpha)
    f.dot(tip, 20, TEXT, alpha)
    f.dot(tip, 14, tint, alpha)


def _count_strip(f, start, point, colour):
    """Show one column per observed bin and fold one population vector to a point."""
    duration = float(f.d["bin_s"])
    counts = f.d["counts"]
    order = np.argsort(f.d["preferred"])
    colours_by_cell = colours(f.d["preferred"][order])
    # Keep neighbouring windows fixed as the bracket steps across them.
    # Freeze a single observed column for the many-to-one transition.
    collapse = point + .46 * (colour - point)
    origin = f.at(0)
    first = int((start - origin) / duration) - 1
    # Round away sub-frame floating-point noise at exact bin boundaries.
    current = int(round((min(f.t, collapse) - origin) / duration, 9))
    active = current - first
    windows = (first + np.arange(25)) % len(counts)
    selected = windows[active]
    angle = f.d["theta0"][f.d["clip"][selected]]
    alpha = ease(f.progress(start, start + .18))
    gather = ease(f.progress(collapse, collapse + .46))
    center = np.array([(TEXT_COLUMN[0] + TEXT_COLUMN[2]) / 2, 518.])
    x, y = center
    if gather < 1:
        x0, y0 = x - 250, y - len(order) * 8
        fade = alpha * (1 - gather)
        bottom = 2 * y - y0
        f.rect((x0 - 18, y0 - 27, x + 268, bottom + 27), PANEL, 22, fade)
        # Use the same square-root contrast as the firing bars. A muted
        # empty cell records a zero count, not a missing observation.
        selected_counts = counts[windows][:, order]
        levels = np.sqrt(selected_counts / max(1, selected_counts.max()))
        for col, column in enumerate(levels):
            lit = col == active
            cx = x0 + 10 + col * 20
            for j, level in enumerate(column):
                cy = y0 + 8 + j * 16
                xx, yy = mix(np.array([cx, cy]), center, gather) if lit else (cx, cy)
                shade = colours_by_cell[j] if level else GRID
                light = (.23 + .77 * level) if level else .42
                opacity = (alpha if lit else .82 * fade) * light
                f.rect((xx - 8, yy - 6, xx + 8, yy + 6), shade, 2, opacity)
        cx = x0 + 10 + active * 20
        f.rect((cx - 11, y0 - 8, cx + 11, bottom + 8), ACCENT, 5, fade, 3)
        for yy in (y0 - 8, bottom + 8):
            f.line((cx - 15, yy), (cx + 15, yy), ACCENT, 5, fade)
    if gather:
        f.halo(center, 75, hd(angle), .85 * gather)
        f.dot(center, 28, TEXT, gather)
        f.dot(center, 22, hd(angle), gather)


def draw(f: Frame) -> None:
    """Trade the tracked key for real count windows during the slicing cue."""
    if not f.blender:
        _stage(f)
    start, point, colour = (part.start - f.scene.start
                            for part in caption_parts(f.scene.captions[2]))
    # The discs clear this gap before the cloud arrives. Keep their hues
    # while the cloud waits for "colour it", then fade the stage on "never see".
    grey = f.cue(3, .28, .38) * (1 - f.cue(3, .76, .91))
    reveal = f.blender and f.at(2, .133) <= f.t < colour + .60
    if grey or reveal:
        rgb = f.pixels[:, :, :3]
        if reveal:
            x = np.arange(rgb.shape[1], dtype=np.float32) * WIDTH / rgb.shape[1]
            grey = np.clip((x - 440) / 40, 0, 1)[None, :, None] * (
                1 - ease(f.progress(colour, colour + .60)))
        lum = rgb.mean(axis=2, keepdims=True, dtype=np.float32)
        rgb[:] = mix(rgb, lum, grey * (lum > 20))
    if f.t >= f.at(0):
        if start <= f.t < colour:
            _count_strip(f, start, point, colour)
        else:
            enter = f.at(0) if f.t < start else colour
            _tracked_key(f, f.t - f.at(0), ease(f.progress(enter, enter + .22)))
        return
    alpha = 1 - ease(f.progress(f.at(0) - .38, f.at(0)))
    x = TEXT_COLUMN[0] + 14
    f.line((x, 416), (x + 106, 416), ACCENT, 6, alpha)
    with f.split_item(0, alpha):
        f.text(f.meta["author"], x, 508, 76, bold=True, a=alpha)
        f.text(f.meta["course"].split(" · ")[0], x, 604, 49, TEXT_DIM, a=alpha)
