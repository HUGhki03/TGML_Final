"""A persistent autoencoder schematic, four losses and three readouts."""

from math import cos, pi, sin, tau

import numpy as np

from video.compose import caption_parts
from video.overlay import Frame, GRID, colours, ease, fit_points, hd, mix, unit
from video.style import ACCENT, ARM, BACKGROUND, BAD, GOOD, PANEL, TEXT, TEXT_DIM

_INPUT = "#80C8EB"
_OUTPUT = "#FFCB72"
_ARMS = ("ae", "grae", "sup", "hybrid")


def _chips(f, arm, alpha):
    pulse = sin(pi * f.cue(1, .72, 1.)) ** 2
    for i, name in enumerate(_ARMS):
        x = 390 + 380 * i
        lit = i == arm or 0 <= f.t - f.at(0, .65) - .25 * i < .25
        edge = 1. if lit else pulse
        color = ARM[name]
        box = (x - 177, 151, x + 177, 234)
        f.rect(box, PANEL, 22, alpha)
        f.rect(box, color, 22, (.34 if lit else .04) * alpha)
        f.rect(box, color, 22, (.58 + .42 * edge) * alpha, 2 + 3 * edge)
        f.item(i + 2, x, 191, 50, TEXT if lit else TEXT_DIM,
               bold=True, a=alpha, align="center")


def _bars(f, x, y, width, height, activity, color, outline=False, alpha=1., side=0):
    # The decoder icon echoes the target in outline. Its heights are a
    # schematic reconstruction, never a second series of measured counts.
    stride = width / len(activity)
    weight = stride / 2 if side else stride
    bottom = y + height / 2
    f.line((x - width / 2, bottom), (x + width / 2, bottom), GRID, 3, alpha)
    for i, value in enumerate(activity):
        cx = x + (i + .5 + .25 * side - len(activity) / 2) * stride
        start = cx, bottom
        end = cx, bottom - value * height
        if not side:
            f.line(start, (cx, bottom - height), color, .65 * stride, .055 * alpha)
        if not value:
            f.dot(start, .22 * weight, color, .6 * alpha)
            continue
        f.line(start, end, color, .77 * weight, alpha)
        if outline:
            f.line(start, end, PANEL, .25 * weight, alpha)


def _funnel(f, y, h, decoder):
    # Mirror the encoder's taper while preserving left-to-right flow.
    x0, x1 = (1258, 1418) if decoder else (502, 662)
    left, right = (h * .34, h) if decoder else (h, h * .34)
    color = _OUTPUT if decoder else _INPUT
    vertices = [(x0, y - left), (x1, y - right), (x1, y + right), (x0, y + left)]
    f.path(vertices, color, 0, .13)
    f.path(vertices, color, 3, .9, True)
    for k in np.linspace(-.75, .75, 7):
        f.line((x0, y + k * left), (x1, y + k * right), color, 2, .38)
    f.arrow((x0 - 71, y), (x0 - 12, y), TEXT_DIM, 5)
    f.arrow((x1 + 12, y), (x1 + 71, y), TEXT_DIM, 5)
    phase = (f.t / 1.7 - .47 * decoder) % 1
    x = mix(x0 - 64, x1 + 64, phase)
    weight = sin(pi * phase)
    f.halo((x, y), 48, color, weight * .48)
    if x0 <= x <= x1:
        span = mix(left, right, (x - x0) / (x1 - x0))
        for k in np.linspace(-.75, .75, 7):
            f.dot((x, y + k * span), 4, color, weight)
    f.dot((x, y), 7, TEXT, weight)


def _compare(f, activity, alpha):
    if not alpha:
        return
    # Both pathways terminate in the same comparison throughout the four
    # arms. The two other loss links switch independently.
    u = (f.t / 1.9) % 1
    box = (800, 790, 1120, 920)
    f.rect(box, PANEL, 20, alpha)
    f.rect(box, ACCENT, 20, alpha * .7, 3)
    for side, color in ((-1, _INPUT), (1, _OUTPUT)):
        x, end = 960 + 696 * side, 960 + 174 * side
        f.path([(x, 631), (x, 840), (x - 15 * side, 855), (end, 855)],
               color, 4, alpha * .72)
        f.arrow((end + side * 47, 855), (end, 855), color, 6, alpha)
        p = mix(x - 15 * side, end, u), 855
        f.halo(p, 42, color, .85 * alpha)
        f.dot(p, 7, TEXT, alpha)
        _bars(f, 960, 855, 288, 97, activity, color, outline=side > 0,
              alpha=alpha, side=side)


def _reference(f, center, radius, alpha, angle=None):
    theta = np.arange(int(f.d["n_sectors"])) * tau / int(f.d["n_sectors"])
    f.dot(center, radius, GRID, alpha, 3)
    for direction, color in zip(unit(theta), colours(theta), strict=True):
        f.line(center + direction * radius * .84, center + direction * radius,
               color, max(3., radius * .06), alpha)
    if angle is not None:
        f.arrow(center, center + .76 * radius * unit(angle),
                hd(angle), max(3., radius * .08), alpha)
        f.dot(center, radius * .088, TEXT, alpha)


def _targets(f, cloud, direction, arm, alpha):
    # Switch the links and the fitted code with the same highlighted chip.
    # Retire PHATE during the preceding pause so supervised has no spring.
    pause = ease(f.progress(f.at(3, 1), f.at(4)))
    geometry = f.cue(3, .65, .70) * (1 - pause) if arm == 1 else float(arm == 3)
    supervision = arm in (2, 3)
    if geometry * alpha > 0:
        a = geometry * alpha
        center = np.array([640., 761.])
        # The archive has PHATE predictions but no PHATE coordinates.
        # A plain ring stands for the target, with no substitute point cloud.
        f.item(6, 545, 758, 50, GOOD, align="right", bold=True, a=a)
        f.dot(center, 61, GOOD, a, 7)
        for i, offset in enumerate((-.4, 0., .4)):
            anchor = cloud[(cloud @ (-1 + offset, 1 + offset)).argmax()]
            end = center + 61 * unit(.7 - offset)
            axis = end - anchor
            normal = axis[::-1] * (-1, 1) / np.linalg.norm(axis)
            t = np.linspace(0, 1, 73)[:, None]
            amplitude = 8 + 2 * sin(tau * f.t / 1.2)
            spring = anchor + t * axis + normal * np.sin(t * tau * 6) * amplitude
            f.path(spring, BACKGROUND, 8, a)
            f.path(spring, GOOD, 4, a)
            f.dot(anchor, 6, GOOD, a)
            f.dot(spring[int(72 * ((f.t / 1.2 + .21 * i) % 1))], 6, TEXT, a)
    if supervision * alpha > 0:
        a = supervision * alpha
        center = np.array([1280., 761.])
        anchor = cloud[cloud.sum(axis=1).argmax()]
        end = center + 70 * unit(2.45)
        f.arrow(anchor, end, _INPUT, 5, a)
        f.dot(mix(anchor, end, (f.t / 1.3) % 1), 7, TEXT, a)
        _reference(f, center, 62, a, direction)
        f.item(7, 1366, 758, 48, _INPUT, bold=True, a=a)


def _network(f, lift, compact):
    # Compress the same drawing twice, leaving room for the readouts first,
    # then the decision rule. The model never cuts away or scales its labels.
    # The pause before "The hybrid does both" ends at 2.42 s of cue 4.
    starts = (f.at(2), f.at(3), f.at(4), f.at(4, .68))
    arm = sum(f.t >= t for t in starts) - 1
    alpha = 1 - f.cue(5, .034, .08)
    _chips(f, arm, alpha)
    large = 1 - f.cue(2, 0., .40)
    y = 491 + large * 87 - 170 * lift - 57 * compact
    h = 144 + large * 44 - 54 * lift - 38 * compact
    title = 302 + large * 39 - 115 * lift - 14 * compact
    bottom = 668 + large * 210 - 223 * lift - 111 * compact
    f.rect((80, 260 - lift * 118, 1840, bottom), PANEL, 26)
    f.item(0, 264, title, 50, _INPUT, bold=True, align="center", a=1 - compact)
    f.item(1, 960, title, 50, TEXT, bold=True, align="center")

    # Slow one uninterrupted clip to the length of this explanation. The
    # same two held-out row IDs drive the bars, state marker and tracked dial.
    clip = f.d["clip"]
    k = f.t / f.scene.duration * (len(clip) - 1)
    i = min(int(k), len(clip) - 2)
    u = ease(k - i)
    rows = clip[i:i + 2]
    counts = f.d["counts"]
    activity = mix(np.sqrt(counts[i]), np.sqrt(counts[i + 1]), u) / np.sqrt(counts.max())
    for side, color in ((-1, _INPUT), (1, _OUTPUT)):
        _bars(f, 960 + side * 696, y, 304, 2 * h, activity, color, outline=side > 0)
        _funnel(f, y, h, side > 0)
    _compare(f, activity, f.cue(2, .30, .45) * alpha)

    # Switch arms using the actual test coordinates of each fit. No
    # interpolated embedding is shown between different model objectives.
    # Once the chip row has cleared, use the GRAE cloud that supplies the
    # real training neighbours in the first readout icon.
    index = _ARMS.index("grae") if not alpha else max(arm, 0)
    cloud = fit_points(f.d["arm_codes"][index], (960, y), 2 * h)
    f.rect((752, y - h - 9, 1168, y + h + 9), BACKGROUND, 16)
    f.rect((752, y - h - 9, 1168, y + h + 9), GRID, 16, 1., 2)
    f.points(cloud, colours(f.d["theta0"]), 1.45 + h * .01, .78)
    for row, strength in zip(rows, (1 - u, u), strict=True):
        p = cloud[row]
        f.halo(p, .25 * h, TEXT, strength * .7)
        f.dot(p, .057 * h, BACKGROUND, strength)
        f.dot(p, .041 * h, hd(f.d["theta0"][row]), strength)
        f.dot(p, .057 * h, TEXT, strength, 2)
    start, stop = f.d["theta0"][rows]
    direction = start + u * np.angle(np.exp(1j * (stop - start)))
    _targets(f, cloud, direction, arm, alpha)
    return bottom


def _neighbours(f, center, r, t, alpha):
    # Use the archived training neighbours and circular vote of one held-out
    # query. A common magnification preserves all distances in the inset.
    row = f.d["clip"][0]
    query = center - (r * .72, 0)
    offsets = f.d["vote_codes"][row] - f.d["arm_codes"][1, row]
    pts = query + offsets * (1, -1) * r / np.linalg.norm(offsets, axis=1).max()
    for j, (p, col) in enumerate(zip(pts, colours(f.d["votes"][row]), strict=True)):
        u = (t / 1.57 - j * .042) % 1
        f.line(p, query, col, 2, .58 * alpha)
        f.dot(p, .077 * r, col, alpha)
        f.dot(mix(p, query, u), .045 * r, TEXT, alpha * sin(pi * u))
    f.dot(query, .135 * r, BACKGROUND, alpha)
    f.dot(query, .135 * r, TEXT, alpha, 3)
    f.dot(query, .059 * r, hd(f.d["knn"][row]), alpha)
    _reference(f, center + (r, 0), .75 * r, alpha, f.d["knn"][row])


def _readout(f, i, center, r, t, alpha):
    if i == 0:
        _neighbours(f, center, r, t, alpha)
        return
    n = int(f.d["n_sectors"])
    theta = np.arange(n) * tau / n
    _reference(f, center, r, alpha)
    if i == 1:
        # d(angle)/d(theta) stays positive throughout the stretch.
        shift = (.55 + .30 * sin(tau * t / 4.7)) * np.sin(theta + .53)
        positions = unit(theta + shift)
        for angle, gap, c in zip(theta, shift, colours(theta), strict=True):
            arc = unit(np.linspace(angle, angle + gap, 16))
            f.path(center + .74 * r * arc, c, 3, .7 * alpha)
    else:
        # A rotation followed by a flip about a diameter. Orthographic
        # projection foreshortens the ring only while it turns edge-on.
        u = 1 - abs(1 - (t / 3.5) % 2)
        turn = 1.85 * (1 - ease((u - .25) / .39))
        flip = cos(pi * ease((u - .65) / .31))
        positions = unit(pi - theta + turn) * (flip, 1)
        path = unit(np.linspace(0., tau, 96)) * (flip, 1)
        f.path(center + .74 * r * path, TEXT_DIM, 3, .72 * alpha)
    f.points(center + .74 * r * positions, colours(theta), .078 * r, alpha)


def _ladder(f, model_bottom, compact):
    alpha = f.cue(5, .11, .16)
    if not alpha:
        return
    parts = caption_parts(f.scene.captions[5])
    # Match both the displayed sentence and the corresponding Kokoro onset.
    top = mix(493, 367, compact)
    bottom = mix(913, 563, compact)
    y = mix(665, 431, compact)
    r = mix(121, 53, compact)
    # All three readouts take the same code as input. The shared branch
    # avoids suggesting that one readout consumes a previous prediction.
    branch = (model_bottom + top) / 2
    f.line((960, model_bottom), (960, branch), TEXT_DIM, 3, alpha)
    f.line((960 - 605 * alpha, branch), (960 + 605 * alpha, branch), TEXT_DIM, 3, alpha)
    for i, phase in enumerate((.226, .391, .715)):
        start = max(parts[i + 1].start - f.scene.start, f.at(5, phase))
        t = f.t - start
        a = ease(t / .26)
        x = 355 + i * 605
        card = (x - 275, top, x + 275, bottom)
        f.rect(card, PANEL, 22, alpha * (.55 + .45 * a))
        f.rect(card, GRID, 22, alpha, 2)
        f.arrow((x, branch), (x, top - 1), ACCENT if t > 0 else TEXT_DIM,
                4, ease((alpha - .85) / .15))
        if t > 0:
            f.rect(card, ACCENT, 22, a * (1 - ease((t - 1.4) / 1.)), 3)
            _readout(f, i, np.array([x, y]), r, t, a)
            f.item(i + 8, x, bottom - mix(62, 44, compact), 50,
                   align="center", bold=True, a=a)


def _decision(f, compact):
    if compact <= 0:
        return
    left, right, axis = 608, 1736, 823
    mid = (left + right) / 2
    margin = float(f.d["margin_deg"])
    # Show the axis and its margin together before classifying any gap.
    a = f.cue(6, .04, .08)
    f.rect((80, 926 - compact * 339, 1840, 926), PANEL, 22, compact)
    f.line((left, axis), (right, axis), TEXT_DIM, 3, a)
    f.text("gap (°)", 510, 873, 49, TEXT_DIM, align="right", a=a)
    for x, deg in ((left, 0), (right, 2 * margin)):
        f.line((x, axis), (x, axis + 11), TEXT_DIM, 3, a)
        f.tick(f"{deg:g}°", x, 873, 48, TEXT_DIM, align="center", a=a)
    for y in range(602, axis, 23):
        f.line((mid, y), (mid, y + 11), ACCENT, 5, a)
    f.tick(f"{margin:g}°", mid, 873, 51, ACCENT, bold=True, align="center", a=a)
    # Fractions of an illustrative axis. These are the three possible
    # interval positions relative to the margin, not measured outcomes.
    for i, (color, center, spread, start) in enumerate((
            (GOOD, .23, .13, .10), (ACCENT, .55, .16, .34), (BAD, .78, .125, .60))):
        y = 630 + i * 72
        x = mix(left, right, center)
        reveal = f.cue(6, start, start + .06)
        # Even during its reveal, the unresolved example must straddle 5°.
        width = (right - left) * spread * mix(.75, 1., f.cue(6, start, start + .13))
        f.item(i + 12, 510, y, 50, color, align="right", bold=True, a=reveal)
        f.line((x - width, y), (x + width, y), color, 7, reveal)
        for end in (x - width, x + width):
            f.line((end, y - 13), (end, y + 13), color, 4, reveal)
        f.dot((x, y), 10, TEXT, reveal)


def draw(f: Frame) -> None:
    """Keep the encoder, real (n, 2) code and decoder visible at every cue."""
    # Let the chips fade before the rising panel reaches their bottom edge.
    lift = f.cue(5, .067, .11)
    compact = f.cue(6, 0., .04)
    bottom = _network(f, lift, compact)
    _ladder(f, bottom, compact)
    _decision(f, compact)
