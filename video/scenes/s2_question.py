"""Read a code three ways, then take the measured angle away."""
from math import tau

import numpy as np

from video.overlay import Frame, GRID, colours, ease, hd, mix, unit
from video.scenes.rings import clip_frame, compass, hook_view, straightening, sweep
from video.style import ACCENT, BACKGROUND, PANEL, TEXT, TEXT_DIM

_CENTRES = (360, 960, 1560)
_DIAL = np.arange(72) * tau / 72
_DIAL_COLORS = colours(_DIAL)


def _cloud(f, center, scale, alpha):
    code, curve, *_ = straightening(f.d)
    f.points(center + scale * code, colours(f.d["theta"]), scale * .038, alpha * .81)
    return center + scale * curve


def _query(f, elapsed):
    """Slow the clip to make each individual ten-neighbour vote visible."""
    clip = f.d["clip"]
    return clip[int(elapsed / .48) % len(clip)]


def vote_dial(f: Frame, center: np.ndarray, radius: float, row: int, a: float) -> None:
    """Show a held-out query's training angles and their circular mean.

    Parameters
    ----------
    center : (2,) array
        Dial centre in pixels.
    radius : float
        Dial radius in pixels.
    row : int
        Held-out row of the archived display code.
    a : float
        Opacity.
    """
    if a <= 0:
        return
    compass(f, center, radius, a)
    for direction, color in zip(unit(_DIAL), _DIAL_COLORS, strict=True):
        f.dot(center + radius * direction, radius * .043, color, a)
    for angle in f.d["votes"][row]:
        tip = center + unit(angle) * (.86 * radius)
        f.line(center, tip, hd(angle), radius * .032, a * .85)
        f.dot(tip, radius * .04, hd(angle), a)
    end = center + unit(f.d["knn"][row]) * (.81 * radius)
    f.line(center, end, BACKGROUND, .087 * radius, a)
    f.arrow(center, end, TEXT, .056 * radius, a)
    f.dot(center, radius * .072, TEXT, a)


def _information(f, x, a):
    elapsed = f.t - f.at(1)
    row = _query(f, elapsed)
    d = f.d
    center = np.array([x + 27, 420])
    scale = 91.
    code, curve, *_ = straightening(d)
    # Apply the very same display transform to the training neighbours.
    # Two non-collinear basis vectors determine the existing 2-D rotation.
    if "_vote_xy" not in d:
        origin = d["curve"].mean(axis=0)
        basis = [0, len(curve) // 4]
        rotate = np.linalg.solve(d["curve"][basis] - origin, curve[basis])
        d["_vote_xy"] = (d["vote_codes"] - origin) @ rotate
    p = center + scale * code[row]
    _cloud(f, center, scale, a * .77)
    # Put a white reticle around the held-out point. Its neighbours are
    # separate training rows, with their own observed colour on each dot.
    pulse = (elapsed / .48) % 1
    f.halo(p, 52, TEXT, .57 * a)
    for pt, angle in zip(center + scale * d["_vote_xy"][row], d["votes"][row], strict=True):
        f.dot(pt, 6, BACKGROUND, a)
        f.dot(pt, 4.5, hd(angle), a)
    f.dot(p, 19 + 8 * pulse, BACKGROUND, a, 7)
    f.dot(p, 19 + 8 * pulse, TEXT, a, 4)
    f.dot(p, 6, TEXT, a)
    f.arrow((x, 588), (x, 622), TEXT_DIM, 4, a)
    vote_dial(f, np.array([x, 762]), 118, row, a)


def traced_ring(f: Frame, center: np.ndarray, scale: float, fraction: float,
                a: float) -> None:
    """Sweep the measured ring in angle order at a scale in pixels per code unit."""
    path = _cloud(f, center, scale, a * .76)
    f.path(path[::18], BACKGROUND, max(6, scale * .155), a * .85, closed=True)
    f.path(path[::18], TEXT_DIM, max(2, scale * .04), a * .67, closed=True)
    sweep(f, path, fraction, a, max(4., scale * .085))


def _topology(f, x, a):
    # One sweep within the spoken question, repeating while the other
    # panels animate. The folded example stops at the first self-crossing.
    cycles = (f.t - f.at(2)) / (f.at(2, 1) - f.at(2))
    phase = ease((cycles % 1) / .9)
    traced_ring(f, np.array([x + 27, 420]), 91., phase, a)
    phi = np.arange(288) * tau / 288 - tau / 4
    folded = np.column_stack([188 * np.cos(phi), -98 * np.sin(2 * phi)]) + (x, 748)
    f.path(folded, GRID, 8, a, closed=True)
    sweep(f, folded, min(phase, .50), a, 8)
    broken = a * ease((cycles - .44) / .10)
    f.dot((x, 748), 38, BACKGROUND, broken)
    f.text("✗", x, 748, 66, align="center", a=broken)


def ruler(f: Frame, center: np.ndarray, radius: float, phase: float, a: float) -> None:
    """Pair real ring marks and equally spaced reference ticks in radians."""
    _, curve, _, theta, _ = straightening(f.d)
    n = len(theta)
    scale = .49 * radius
    _cloud(f, center, scale, a * .60)
    f.path(center + scale * curve[::18], TEXT, radius * .02, a * .86, closed=True)
    compass(f, center, radius, a, color=TEXT_DIM, minor=False)
    marks = center + scale * curve[::len(curve) // n]
    # Concentric views keep the connecting lines short even where the
    # neighbouring sectors occupy very different lengths of the fitted ring.
    r = radius * .041
    for j, (p, v, col) in enumerate(zip(marks, unit(theta), colours(theta), strict=True)):
        visible = a * ease(phase * (n + 2) - j)
        q = center + radius * v
        highlight = ease(1 - abs((phase * n - j + n / 2) % n - n / 2))
        f.line(p, q, col, radius * .013, .80 * visible)
        f.line(q - v * r * 1.8, q + v * r * 1.7, col, r * .68, visible)
        for point in (p, q):
            f.halo(point, r * 3.5, col, visible * highlight)
            f.dot(point, 1.45 * r, BACKGROUND, visible)
            f.dot(point, r, col, visible)
            f.dot(point, r, TEXT, visible * (.56 + .44 * highlight), r * .22)


def _opening(f, fade):
    # Keep the PC projection separate from the GRAE fit across the dissolve.
    settle = f.cue(0, .54, .95)
    camera = f.cue(0, 0, .61)
    pts = hook_view(f.d["pca"], camera)
    # Clear the highest outlier during the turn without changing either
    # endpoint, especially the exact hand-off from the Blender camera.
    pts[:, 1] += 8 * np.sin(np.pi * camera)
    center = np.array([960., 503.])
    pts = (pts - center) * mix(1., .41, settle)
    pts += mix(center, np.array([_CENTRES[0], 420.]), settle)
    f.points(pts, colours(f.d["theta0"]), mix(5.1, 3.4, settle), (1 - fade) * .86)


def _sleep(f, a):
    """Keep activity moving after the head arrow and its dial disappear."""
    f.rect((255, 242, 1665, 820), BACKGROUND, 50, a)
    f.rect((255, 242, 1665, 820), GRID, 50, a, 3)
    arena, dial = np.array([510., 530.]), np.array([949., 530.])
    awake = a * (1 - f.cue(4, .44, .70))
    seconds = f.t - f.at(4)
    angle = clip_frame(f.d, seconds)[0]
    f.dot(arena, 175, PANEL, a)
    f.dot(arena, 175, TEXT_DIM, a * .77, 5)
    f.dot(arena, 157, GRID, a, 2)
    for v in unit(_DIAL[::3]):
        f.dot(arena + 166 * v, 2.5, TEXT_DIM, a * .68)
    # A top-down head marker with a short trail of tracked directions.
    for i in range(20):
        phi = clip_frame(f.d, max(0., seconds - .033 * i))[0]
        f.dot(arena + unit(phi) * 136, 6, hd(phi), awake * (1 - i / 20))
    f.arrow(arena, arena + unit(angle) * 139, hd(angle), 15, awake)
    f.dot(arena, 15, TEXT, awake)
    compass(f, dial, 151, awake)
    for direction, col in zip(unit(_DIAL), _DIAL_COLORS, strict=True):
        f.dot(dial + 151 * direction, 7.5, col, awake)
    f.arrow(dial, dial + unit(angle) * 126, TEXT, 9, awake)
    f.dot(dial, 11, TEXT, awake)
    f.text("?", *dial, 181, ACCENT, bold=True, align="center", a=f.cue(4, .62, .75))
    traced_ring(f, np.array([1410., 530.]), 130., (seconds / 2.6) % 1, a)


def draw(f: Frame) -> None:
    """Reveal one panel per question and replace the labels with a sleep vignette."""
    cards = f.cue(0, .52, .70)
    dissolve = ease(f.progress(f.at(0, 1), f.at(1)))
    sleep = f.cue(4, 0, .13)
    for i, x in enumerate(_CENTRES):
        if sleep == 1:
            break
        reveal = 0. if f.t < f.at(i + 1) else .77 + .23 * f.cue(i + 1, 0, .11)
        box = (x - 278, 148, x + 278, 915)
        active = f.cue(0, .86, 1.) if i == 0 else reveal
        f.rect(box, PANEL, 27, cards * (.58 + .42 * active) * (1 - sleep))
        f.rect(box, ACCENT, 27, active * .88 * (1 - f.cue(i + 2)) * (1 - sleep), 3)
        if not reveal:
            if i == 0 and dissolve > 0:
                _cloud(f, np.array([x + 27, 420]), 91., dissolve * .77)
            elif i == 1:
                _cloud(f, np.array([x + 27, 420]), 91., cards * .28)
            elif i == 2:
                _cloud(f, np.array([x, 578]), .49 * 230, cards * .28)
            continue
        reveal *= 1 - sleep
        f.item(i, x, 199, 56, align="center", bold=True, a=reveal)
        f.line((x - 236, 250), (x + 236, 250), GRID, 2.5, reveal)
        if i == 0:
            _information(f, x, reveal)
        elif i == 1:
            _topology(f, x, reveal)
        else:
            elapsed = f.t - f.at(3)
            ruler(f, np.array([x, 578]), 230., elapsed / 3.3, reveal)
    if f.t < f.at(1):
        _opening(f, dissolve)
    if sleep > 0:
        _sleep(f, sleep)
