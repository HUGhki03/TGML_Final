"""Recall the three questions, animate calibration, then clear the end card."""
from math import sin, tau

import numpy as np

from video.overlay import Frame, GRID, colours, ease, hd, mix, unit
from video.scenes.rings import beads, clip_frame, compass, straightening
from video.scenes.s2_question import ruler, traced_ring, vote_dial
from video.style import BACKGROUND, BAD, GOOD, PANEL, TEXT, TEXT_COLUMN, TEXT_DIM


def _stage(f):
    """A wordless fallback for previewing the three Blender beats."""
    z, curve, _, theta, _ = straightening(f.d)
    # An empty dashed outline denotes the proposed second recording. There
    # are no observed points to show for a second animal or for a sleep angle.
    show = 1 - f.cue(3, .77, 1.)
    lift = f.cue(2, 0., .24) * show
    # Match Blender's interval, which includes the pause before the next cue.
    animal = f.progress(f.at(2), f.at(3))
    plan = ease((animal - .50) / .15) * show
    angle = .19 * sin(tau * f.t / f.scene.duration)
    rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    left = np.array([401, mix(512, 365, lift)])
    right = np.array([948, 508])
    scale = mix(172, 126, lift)
    f.halo(left, mix(310, 218, lift), "#295d84", .24)
    f.points(left + z @ rotation * scale, colours(f.d["theta"]), 4., .77)
    path = left + curve @ rotation * scale
    f.path(path[::12], TEXT, 3.5, .9, True)
    beads(f, path[::len(curve) // len(theta)], theta, 10, 1.)
    if plan > 0:
        for phi in np.arange(24) * tau / 24:
            arc = unit(phi + np.linspace(0, tau / 39, 7))
            f.path([388, 732] + arc * mix(88, 136, plan), TEXT_DIM, 5, plan)
    compass(f, right, 220, show)
    beads(f, right + unit(theta) * 188, theta, 10, show)
    phi = clip_frame(f.d, f.t)[0]
    awake = 1 - f.cue(3, .06, .73)
    f.arrow(right, right + unit(phi) * 158, hd(phi), 10., awake)
    f.dot(right, 10, TEXT, awake)


def _recap(f):
    left, _, right, _ = TEXT_COLUMN
    elapsed = f.t - f.at(0)
    # Make room below for calibration without interrupting the verdict.
    # Keep the marks bright for over four seconds after the cross lands.
    compact = ease(f.progress(f.at(0, .95), f.at(1)))
    opacity = 1 - .30 * f.cue(1, .45, .55)
    top = mix(290, 210, compact) + 199 * f.cue(2, 0, .20)
    pitch = mix(238, 121, compact)
    half = mix(103, 54, compact)
    scale = mix(1., .66, compact)
    for i, (start, verdict) in enumerate(((.05, .50), (.12, .60), (.19, .76))):
        a = opacity * f.cue(0, start, start + .065)
        if a <= 0:
            continue
        y = top + i * pitch
        box = (left + 6, y - half, right - 14, y + half)
        f.rect(box, PANEL, 26, a)
        f.rect(box, GRID, 26, a, 2)
        p = np.array([left + 91, y])
        if i == 0:
            row = f.d["clip"][int(elapsed / .48) % len(f.d["clip"])]
            vote_dial(f, p, 64 * scale, row, a)
        elif i == 1:
            traced_ring(f, p + (10, 0), 43 * scale, f.cue(0, .12, .45), a)
        else:
            ruler(f, p, 67 * scale, 1 + elapsed / 2.8, a)
        f.item(i, left + 176, y, 48, bold=True, a=a)
        ink = GOOD if i < 2 else BAD
        mark = opacity * f.cue(0, verdict, verdict + .07)
        f.dot((right - 70, y), 37, ink, .16 * mark)
        f.text("✓" if i < 2 else "✗", right - 70, y, 65, align="center", a=mark)


def _calibrate(f):
    """Snap the code onto its ruler, then pull it with a second loop."""
    left, _, right, _ = TEXT_COLUMN
    a = f.cue(1, 0, .065) * (1 - ease(f.progress(f.at(1, 1), f.at(2))))
    if a <= 0:
        return
    arrival = f.cue(1, .59, .78)
    tug = f.cue(1, .72, .91)
    center = np.array([(left + right) / 2 - 106 * arrival, 706.])
    r = 153.
    _, curve, _, theta, _ = straightening(f.d)
    # A wave of labels reaches the two sides of the ring in angle order.
    # The periodic delay keeps the two ends of the sampled curve together.
    vertices = curve[::15]
    phi = np.arange(len(vertices)) * tau / len(vertices)
    target = center + r * unit(phi)
    # A sparse set of labelled bearings illustrates calibration. The moving
    # positions are schematic throughout the transition.
    u = np.clip(2.6 * f.cue(1, .025, .47) - .8 * (1 - np.cos(phi)), 0., 1.)
    amount = (u * u * (3 - 2 * u))[:, None]
    shape = mix(center + .69 * r * vertices, target, amount)
    decoy = np.array([right - 102, 805.])
    direction = (decoy - center) / np.linalg.norm(decoy - center)
    strength = np.clip(unit(phi) @ direction, 0, 1) ** 3
    shape += strength[:, None] * direction * (43 + 6 * sin(tau * f.t)) * tug
    compass(f, center, r, a, color=TEXT_DIM)
    for v in unit(theta):
        f.line(center + (r - 17) * v, center + (r + 16) * v, TEXT_DIM, 4, a)
    count = len(theta)
    stride = len(phi) // count
    for j in range(0, len(phi), stride):
        f.line(shape[j], target[j], hd(phi[j]), 3, a * .85)
    if arrival:
        rose = "#FF879C"
        b = arrival * a
        radius = mix(26, 76, arrival)
        f.dot(decoy, radius, rose, b * .11)
        f.dot(decoy, radius, rose, b, 7)
        for v in unit(theta + f.t * .83):
            f.dot(decoy + radius * v, 7, rose, b)
        # Join the facing arcs so the tethers never cut through either loop.
        bearing = np.arctan2(-direction[1], direction[0])
        for j in (-1, 0, 1):
            k = (np.argmax(strength) + j * stride) % len(phi)
            point = decoy - radius * unit(bearing - .65 * j)
            f.line(shape[k], point, rose, 3, .72 * b)
            f.dot(point, 7, TEXT, b)
    f.path(shape, BACKGROUND, 12, a, closed=True)
    f.path(shape, TEXT, 4, a, closed=True)
    beads(f, shape[::stride], theta, 11, a)
    dots = stride // 3
    for j in range(0, len(phi), dots):
        if j % stride:
            f.dot(shape[j], 6, hd(phi[j]), a * f.cue(1, .27, .45))


def draw(f: Frame) -> None:
    """Hold the verdict beside the proposed tests until the credits begin."""
    if not f.blender:
        _stage(f)
    if f._end_card:
        f.credits()
        return
    _recap(f)
    if f.at(1) <= f.t < f.at(2):
        _calibrate(f)
