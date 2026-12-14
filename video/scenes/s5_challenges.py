"""Training and evaluation pitfalls, followed by the three misses and the pilot."""
from functools import lru_cache
from math import ceil, cos, sin, tau

import numpy as np

from video.overlay import Frame, GRID, colours, ease, hd, mix, unit
from video.scenes.rings import clip_frame, compass
from video.style import ACCENT, ARM, BACKGROUND, BAD, GOOD, PANEL, TEXT, TEXT_DIM

# Training, validation and test use colours distinct from those of the models.
_ROLES = ("#5B6B82", "#56B4E9", TEXT)
# The last tile enters with "The label-free circular coordinate" at the
# third display cue, before the word "pilot" at the end of its sentence.
_FAILURES = (.235, .311, .421, .534)
_HOP = .028


def _badge(f, number, x, y, radius, a=1.):
    f.dot((x, y), radius, ACCENT, .12 * a)
    f.dot((x, y), radius, ACCENT, a, 3)
    f.text(str(number), x, y, round(1.27 * radius), ACCENT, bold=True, align="center", a=a)


def _intro(f):
    settle = ease(f.progress(f.at(0, 1), f.at(1)))
    for i, x in enumerate((360, 960, 1560)):
        a = (1 - settle) * (1. if i == 0 else f.cue(0, (i - 1) * .35, (i - 1) * .35 + .30))
        if i == 0:
            _badge(f, 1, mix(x, 960, settle), mix(528, 211, settle), mix(85, 40, settle))
        else:
            _badge(f, i + 1, x, 528, 85, a)
            f.line((x - 472, 528), (x - 128, 528), GRID, 5, a)


def _autoencoder(f, p, radius, color, a):
    """Keep the same encoder bottleneck silhouette in both comparison rows."""
    face = np.array([[-1., -.76], [-.23, -.22], [-.23, .22], [-1., .76]])
    for sign in (-1, 1):
        vertices = p + face * [sign * radius, radius]
        f.path(vertices, color, 0, a * .32)
        f.path(vertices, color, 4, a, closed=True)
    for dy in (-.12, .12):
        f.dot(p + [0, dy * radius], .085 * radius, TEXT, a)


def _readout(f, p, r, i, col, a):
    """Icons for pooling neighbours, moving ticks and a rigid rotation."""
    f.dot(p, r, BACKGROUND, a)
    f.dot(p, r, col, a, 4)
    if i == 0:
        for direction in unit(np.arange(5) * tau / 5):
            q = p + r * .60 * direction
            f.line(p, q, TEXT_DIM, 2, a)
            f.dot(q, r * .11, col, a)
        f.dot(p, r * .16, TEXT, a)
    elif i == 1:
        phi = np.arange(9) * tau / 9
        v = unit(phi + .63 * np.sin(phi))
        f.dot(p, r * .55, TEXT_DIM, a, 2)
        for direction in v:
            f.line(p + r * .43 * direction, p + r * .70 * direction, TEXT, 3, a)
    else:
        f.path(p + .60 * r * unit(np.linspace(-.4, 4.4, 45)), TEXT, 3, a)
        f.arrow(p + r * np.array([-.53, .34]), p + r * np.array([.04, .62]),
                TEXT, .11 * r, a)


def _ladder(f, left, width, shrink, labels):
    head = labels * f.cue(1, .12, .29)
    cut = f.cue(1, .56, .66)
    a = labels * (.33 + .67 * f.cue(1, .0, .12))
    if labels:
        p = np.array([left + .25 * width, 392])
        q = np.array([left + .75 * width, 392])
        r = min(.14 * width, 111)
        _autoencoder(f, p, r, ARM["sup"], a)
        start, end = p + [r * 1.3, 0], q - [r * 1.28, 0]
        f.arrow(start, end, TEXT_DIM, 6, head * (1 - .6 * cut))
        angle = clip_frame(f.d, f.t)[0]
        pulse = (f.t - f.at(1, .12)) % 1.
        f.dot(mix(start, end, pulse), 8, hd(angle), head * (1 - cut))
        compass(f, q, r, head)
        f.dot(q, r, ARM["sup"], head, 6)
        f.arrow(q, q + unit(angle) * r * .82, hd(angle), r * .075, head * (1 - cut))
        f.dot(q, 9, TEXT, head * (1 - cut))
        edge = np.array([r, -r]) * .93
        for ink, weight in ((BACKGROUND, 18), (BAD, 10)):
            f.line(q - edge, q + (2 * cut - 1) * edge, ink, weight, head * cut)
        f.line((left + 40, 541), (left + width - 40, 541), GRID, 2, labels)

    # The vertical link changes arm at fixed kNN. Both later comparisons
    # stay on the GRAE row. All readouts can still be applied to either code.
    radius = mix(min(.074 * width, 64.), 35., shrink)
    xs = left + width * np.array([.13, .37, .61, .85])
    ys = mix(np.array([632., 807.]), np.array([212., 321.]), shrink)
    for i, arm in enumerate(("grae", "sup")):
        y = ys[i]
        col = ARM[arm]
        lit = .28 + .72 * f.cue(1, .57, .70)
        _autoencoder(f, np.array([xs[0], y]), radius, col, lit)
        f.line((xs[0] + radius * 1.3, y), (xs[-1], y), GRID, 6)
        for j, x in enumerate(xs[1:]):
            _readout(f, np.array([x, y]), radius, j, col, lit)
    path = np.array([(xs[1], ys[1]), (xs[1], ys[0]), (xs[2], ys[0]), (xs[3], ys[0])])
    for j, (p, q) in enumerate(zip(path[:-1], path[1:], strict=True)):
        start = .61 + j * .11
        u = f.cue(1, start, start + .11)
        edge = (q - p) / np.linalg.norm(q - p) * (radius + 3)
        f.line(p + edge, mix(p + edge, q - edge, u), ACCENT, 6, u)
        f.dot(p, radius + 5, ACCENT, u, 3)
        f.dot(q, radius + 5, ACCENT, u, 3)


def _guards(edges, roles, guard_s):
    """Yield training-side cuts in seconds at actual internal boundaries."""
    for boundary, before, after in zip(edges[1:-1], roles[:-1], roles[1:], strict=True):
        if before == 0 and after != 0:
            yield boundary - guard_s, boundary
        if before != 0 and after == 0:
            yield boundary, boundary + guard_s


def _timeline(f, left, right, top, height, active=None, *, a=1., guards=1.):
    """Show the five folds on the real wake clock, preserving every guard."""
    edges, roles = f.d["edges"], f.d["roles"]
    scale = (right - left) / edges[-1]
    x = left + edges * scale
    dy = height / len(roles)
    glow = .14 * guards + .65 * sin(np.pi * guards)
    for k, row in enumerate(roles):
        y = top + dy * k
        bottom = y + .8 * dy
        visible = a if active is None or k == active else .57 * a
        for i, role in enumerate(row):
            f.rect((x[i], y, x[i + 1], bottom), _ROLES[role], 3, visible)
        for edge in x[1:-1]:
            f.line((edge, y), (edge, bottom), PANEL, 2, a)
        for lo, hi in _guards(edges, row, f.d["guard_s"]):
            # Backlight the cut without enlarging its measured width.
            if glow > 0:
                center = left + .5 * (lo + hi) * scale
                for yy in np.linspace(y + 6, bottom - 6, 4):
                    f.halo((center, yy), 12, ACCENT, glow * a)
            f.rect((left + lo * scale, y, left + hi * scale, bottom), ACCENT, 0, guards * a)
        if k == active:
            j = int(np.flatnonzero(row == 2)[0])
            f.dot(((x[j] + x[j + 1]) / 2, (y + bottom) / 2), dy * .19, PANEL, a)


@lru_cache(maxsize=1)
def _draw_order(seed, n):
    """Give each frame of the bootstrap example the same draw with replacement."""
    return np.random.default_rng(seed).integers(n, size=n)


def _resample(f, left, right, a):
    palette = ("#8765B5", "#748BBD", "#377FAD", "#307C8D", "#427B64", "#9E7975")
    n = len(palette)
    order = _draw_order(int(f.d["seed"]), n)
    width = (right - left) / n
    x = left + (np.arange(n) + .5) * width

    def block(k, p, opacity):
        cx, cy = p
        half = width * .45
        f.rect((cx - half, cy - 29, cx + half, cy + 29), palette[k], 9, opacity)
        # Carry the same small raster with each resampled block, including
        # repeated ones. Only the order of whole blocks changes.
        for i in range(5):
            h = 7 + (5 * k + 7 * i) % 14
            xx = cx + (i - 2) * half * .34
            f.line((xx, cy - h), (xx, cy + h), TEXT, 3, opacity)

    for j in range(n):
        block(j, (x[j], 705), a)
    for j, k in enumerate(order):
        begin = .76 + j * .032
        u = f.cue(2, begin, begin + .078)
        p, q = np.array([x[k], 705]), np.array([x[j], 846])
        f.line(p, mix(p, q, u), TEXT_DIM, 3, a * u * (1 - .72 * u))
        block(k, mix(p, q, u), a * ease(u * 3))


def _blocks(f, left, width, shrink, labels):
    lo, hi = left + 40, left + width - 40
    split = f.cue(2, .34, .43)
    # First inspect neighbours in a single recorded clip. The raster clears
    # before the full-session folds, which cover a different time scale.
    if split < 1:
        a = f.cue(2, .056, .105) * (1 - split)
        counts = f.d["counts"]
        rows, cells = counts.shape
        dx, dy = (hi - lo) / rows, 403 / cells
        for i, j in zip(*np.nonzero(counts), strict=True):
            x, y = lo + i * dx, 337 + j * dy
            f.rect((x, y, x + .83 * dx, y + .83 * dy), "#75D1D5", 1,
                   a * min(1., .3 + .12 * counts[i, j]))
        x = mix(lo, hi - 2 * dx, f.cue(2, .08, .33))
        f.rect((x, 325, x + 2 * dx, 753), ACCENT, 4, a, 4)
    if not split:
        return
    n = len(f.d["roles"])
    which = min(int(f.progress(f.at(2, .36), f.at(2, .72)) * n), n - 1)
    guards = f.cue(2, .57, .65)
    _timeline(f, lo, hi, mix(316, 177, shrink), mix(249, 193, shrink),
              which if f.phase(2) < .76 else None, a=split, guards=guards)
    f.item(0, left + width / 2, 602, 48, ACCENT, align="center", bold=True, a=labels * guards)
    _resample(f, lo, hi, labels * f.cue(2, .74, .79))


def _filter(f, x, shrink, a):
    # A geometric illustration of a dense ring with sparse points around
    # and inside it. The neighbouring persistence bars carry the actual data.
    p = np.array([x - 125 * shrink, mix(400, 267, shrink)])
    # Leave clearance above the sparse outliers for the card badge.
    r = mix(85, 65, shrink)
    drop = f.cue(3, .72, .945)
    count = 180
    phi = np.arange(count) * tau / count
    distance = 1 + .09 * np.cos(31 * phi) + .105 * np.sin(77 * phi)
    points = p + r * distance[:, None] * unit(phi)
    f.points(points, colours(phi), r * .055, .90 * a)
    for j, v in enumerate(unit(phi[::4])):
        pos = .32 + .32 * sin(j * 3.41) if j % 2 else 1.43 + .09 * cos(j)
        f.dot(p + r * pos * v, r * .052, TEXT_DIM, a * (1 - drop))
    length = int(count * f.cue(3, .765, .989))
    f.path(p + r * unit(phi[:length]), TEXT, r * .037, a, closed=length == count)


def _ratios(f, left, width, shrink, labels):
    a = f.cue(3, .055, .175)
    center = left + width / 2
    # Separate the loop and the bars horizontally before the rising bars
    # reach the loop. Their vertical motion still follows the card edge.
    slide = ease(shrink / .52)
    _filter(f, center, slide, a)
    pairs = [(float(f.v[k]), float(f.v[k + "null"])) for k in ("loopF", "loopU")]
    ceiling = ceil(max(v for row in pairs for v in row))
    x = left + 43 + slide * (width / 2 - 42)
    scale = (left + width - 43 - x) / ceiling
    null = f.cue(3, .27, .42)
    for i, (value, control) in enumerate(pairs):
        y = mix(617 + i * 141, 207 + i * 80, shrink)
        grow = f.cue(3, .46, .70) if i == 0 else null
        f.item(i + 1, x, y - 48, 48, bold=True, a=labels * grow)
        for j, (val, ink, amount) in enumerate(((value, GOOD, grow), (control, TEXT_DIM, null))):
            yy = y + j * 30
            f.rect((x, yy - 9, x + scale * ceiling, yy + 9), GRID, 5, .59 * amount)
            f.rect((x, yy - 9, x + scale * val * amount, yy + 9), ink, 5, amount)
    f.rect((center - 81, 856, center - 25, 874), TEXT_DIM, 5, labels * null)
    f.item(3, center - 7, 865, 48, TEXT_DIM, bold=True, a=labels * null)


def _cards(f):
    badges = 1 - ease(f.progress(f.at(3, 1), f.at(4)))
    labels = 1 - f.cue(4, 0., .024)
    shrink = f.cue(4, .024, .112)
    joins = (1., f.cue(2, 0., .08), f.cue(3, 0., .10))
    gap = 35.
    width = (1760 + gap) / sum(joins) - gap
    left = 80.
    for i, (join, content) in enumerate(zip(joins, (_ladder, _blocks, _ratios), strict=True)):
        if join == 0:
            break
        w = (width + gap) * join - gap
        visible = ease((w - 140) / 100)
        if visible:
            box = (left + 2, 148, left + w - 2, mix(915, 385, shrink))
            f.rect(box, PANEL, 26, visible)
            active = labels * (1 - f.cue(i + 2, 0., .11))
            f.rect(box, ACCENT, 26, .89 * active * visible, 3)
            _badge(f, i + 1, left + w / 2, 211, 40, badges * visible)
            if w > 280:
                content(f, left, w, shrink, labels)
        left += width + gap


def _rare(f, center, a):
    # Equal-angle ticks remain in place across the faded quadrant.
    angles = np.arange(48) * tau / 48
    for j, (direction, ink) in enumerate(zip(unit(angles), colours(angles), strict=True)):
        alpha = a * (.13 if j < 12 else 1.)
        f.line(center + 86 * direction, center + 112 * direction, ink, 8, alpha)
    f.path(center + 119 * unit(np.linspace(0, tau / 4, 33)), ACCENT, 3, .86 * a)
    f.arrow(center, center + 71 * unit(tau / 8), ACCENT, 6, a)
    f.dot(center, 8, TEXT, a)


def _density(f, center, a):
    x, y = center
    f.path([(x - 119, y - 93), (x - 119, y + 93), (x + 119, y + 93)], TEXT_DIM, 3, a)
    for yy in (y - 47, y, y + 47):
        f.line((x - 119, yy), (x + 119, yy), GRID, 3, a)
    # Keep the small positive slope distinct from the flat reference.
    trend = 105 * float(f.v["gamma"])
    f.line((x - 105, y + trend), (x + 105, y - trend), ACCENT, 7, a)
    for side in (-1, 1):
        f.dot((x + side * 105, y - side * trend), 9, ACCENT, a)


def _decoy(f, center, a):
    other = center + [76, 45]
    phi = np.arange(96) * tau / 96
    unit_pts = unit(phi)
    # The competing ring pulls repeatedly, keeping the long transition into
    # the pilot comparison live without introducing another measurement.
    pull = .5 + .5 * sin(tau * f.t / 2.45)
    points = center + [-64, -21] + 86 * unit_pts
    points += (np.clip(unit_pts[:, 0], 0, 1) ** 3)[:, None] * [54 * pull, 15 * pull]
    f.path(points, "#69BFF5", 7, a, closed=True)
    f.dot(other, 72, "#FF879C", a, 7)
    for v in unit(phi[::8] + f.t):
        f.dot(other + 72 * v, 6, "#FF879C", a)
    f.arrow(points[0], points[0] + [46, 26], TEXT, 5, a)


def _pilot(f, center, a):
    x, y = center
    baseline = y + 98
    initial, latest = (float(value.strip("°")) for value in f.items[7].split() if "°" in value)
    f.line((x - 137, baseline), (x + 137, baseline), GRID, 4, a)
    for side, value, col in ((-1, initial, TEXT_DIM), (1, latest, ACCENT)):
        cx = x + side * 84
        height = 195 * a * value / max(initial, latest)
        f.rect((cx - 32, baseline - height, cx + 32, baseline), col, 8, a)
    f.text("≠", x, y + 11, 83, ACCENT, bold=True, align="center", a=a)


def _failures(f):
    _cards(f)
    for i, (start, icon) in enumerate(zip(_FAILURES, (_rare, _density, _decoy, _pilot),
                                          strict=True)):
        amount = f.cue(4, start, start + _HOP)
        x = 291 + i * 446
        if i < 3 and amount < 1:
            empty = f.cue(4, .123, .155) * (1 - amount)
            f.rect((x - 209, 422, x + 209, 878), GRID, 24, empty, 3)
        if amount <= 0:
            continue
        # Land before the fade finishes so the first two labels are still
        # for most of the short interval between their spoken cues.
        travel = f.cue(4, start, start + .019)
        hop = 38 * (1 - travel) - 17 * sin(travel * np.pi)
        f.rect((x - 209, 422 + hop, x + 209, 878 + hop), PANEL, 24, amount)
        icon(f, np.array([x, 606 + hop]), amount)
        if i < 3:
            f.dot((x + 154, 480 + hop), 33, BAD, .16 * amount)
            f.text("✗", x + 154, 480 + hop, 61, align="center", a=amount)
        word = ("directions", "density", "decoys", "pilot")[i]
        f.item(i + 4, x, 801 + hop, 50, ACCENT if i == 3 else TEXT, a=amount,
               align="center", bold=True, width=397, lines=2, breaks=(word,))


def draw(f: Frame) -> None:
    """Animate guarded folds and persistence before showing all four outcomes."""
    if f.t < f.at(1):
        _intro(f)
    elif f.t < f.at(4):
        _cards(f)
    else:
        _failures(f)
