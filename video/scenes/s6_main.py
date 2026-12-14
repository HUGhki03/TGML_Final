"""The recorded ring, arc-length compass, pooled gaps and tuning control."""
from math import ceil, sin, tau

import numpy as np

from video.overlay import Frame, GRID, colours, ease, mix, unit
from video.scenes.rings import beads, compass, errors, straightening, sweep
from video.style import ACCENT, ARM, BACKGROUND, BAD, GOOD, PANEL, TEXT, TEXT_COLUMN, TEXT_DIM


_LEFT = TEXT_COLUMN[0] + 30
_RIGHT = TEXT_COLUMN[2] - 40


def _bar(f, y, row, scale, amount, color, a=1., initial=0.):
    """Animate only the fill. The whisker always has its measured endpoints."""
    if a <= 0:
        return
    value, lo, hi = row * scale
    extent = mix(initial * scale, value, amount)
    f.rect((_LEFT, y - 13, _RIGHT, y + 13), GRID, 7, .65 * a)
    f.rect((_LEFT, y - 13, _LEFT + extent, y + 13), color, 5, a)
    if amount < 1:
        return
    # Outline narrow intervals too. The simulated CI spans just a few pixels.
    for ink, width in ((BACKGROUND, 7), (TEXT, 3)):
        f.line((_LEFT + lo, y), (_LEFT + hi, y), ink, width, a)
        for x in (lo, hi):
            f.line((_LEFT + x, y - 13), (_LEFT + x, y + 13), ink, width, a)
    f.dot((_LEFT + value, y), 5, TEXT, a)


def _axis(f, label, top, maximum, alpha, *, threshold=False):
    """One scale for the displayed rows. Only gap scores have a margin."""
    step = float(f.d["margin_deg"])
    scale = (_RIGHT - _LEFT) / maximum
    f.text(label, _LEFT, top, 47, TEXT_DIM, bold=True, a=alpha)
    y = top + 96
    f.line((_LEFT, y), (_RIGHT, y), GRID, 3, alpha)
    for value in range(maximum + 1):
        x = _LEFT + value * scale
        major = value % step == 0
        mark = threshold and value == step
        ink = ACCENT if mark else TEXT_DIM
        f.line((x, y - (13 if major else 6)), (x, y), ink, 2.5, alpha)
        if major:
            f.tick(f"{value}°" if mark else str(value), x, y - 46, 48,
                   ink, bold=mark, align="center", a=alpha)
    return scale


def _reference(f, a):
    """Compare the same kNN readout on both codes, with Bayes as a tick."""
    if a <= 0:
        return
    values = [float(f.v[name]) for name in ("graeKnn", "supervisedKnn", "bayes")]
    step = int(f.d["margin_deg"])
    maximum = step * ceil(max(values) / step)
    f.rect((1294, 238, 1836, 806), PANEL, 24, a)
    scale = _axis(f, "error (°)", 286, maximum, a)
    grae, sup, bayes = (_LEFT + value * scale for value in values)
    # Fade in at the measured lengths. A growing bar would temporarily
    # imply both codes beat the reference tick.
    for i, (y, end, ink) in enumerate(((490, grae, GOOD), (644, sup, ARM["sup"]))):
        f.item(i, _LEFT, y - 54, 46, bold=True, a=a)
        f.rect((_LEFT, y - 13, _RIGHT, y + 13), GRID, 7, a)
        f.rect((_LEFT, y - 13, end, y + 13), ink, 5, a)
        for color, width in ((BACKGROUND, 7), (ARM["bayes"], 3)):
            f.line((bayes, y - 23), (bayes, y + 23), color, width, a)
    f.item(2, _LEFT, 735, 47, ARM["bayes"], a=a)
    f.path([(bayes, 667), (bayes, 735), (_LEFT + 277, 735)], ARM["bayes"], 3, a)

    # Project each endpoint down or up to the same half-degree bracket.
    gap = a * f.cue(1, .71, .76)
    f.line((grae, 490), (grae, 561), ACCENT, 4, gap)
    f.line((sup, 537), (sup, 644), ACCENT, 4, gap)
    f.line((sup, 549), (grae, 549), ACCENT, 5, gap)
    f.text(f"{f.v['GI']}°", _RIGHT, 549, 47, ACCENT, align="right", bold=True, a=gap)


def _gaps(f):
    # Hold the comparison from "twelve-degree" to "ordering gap". The
    # absolute-error and paired-gap axes never coexist.
    _reference(f, f.cue(1, .37, .41) * (1 - f.cue(2, .45, .515)))
    panel = f.cue(2, .515, .57)
    if not panel:
        return
    d = f.d
    # Grow the card with each observation. An empty track would look like
    # an observed zero, particularly before the metric and control arrive.
    order = f.cue(2, .515, .59)
    metric = f.cue(3, .86, .925)
    folds = f.cue(4, .12, .20)
    control = f.cue(5, .61, .68)
    bottom = (560 + 118 * f.cue(3, .82, .86)
              + 67 * f.cue(4, .055, .12) + 150 * f.cue(5, .565, .61))
    f.rect((1294, 155, 1836, bottom), PANEL, 24, panel)
    maximum = ceil(max(d["gm_folds"].max(), d["gaps"].max()))
    scale = _axis(f, "gap (°)", 199, maximum, panel, threshold=True)
    margin = float(d["margin_deg"])
    mx = _LEFT + scale * margin
    # Time offsets are relative to each Kokoro WAV. "Ordering gap" begins
    # at 1.77 s and "over six degrees" at 7.4 s, after the rotation clause.
    for i, (y, cue, start, stop) in enumerate((
        (392, 2, .515, .635), (510, 2, .515, .78), (628, 3, .86, .975),
    )):
        show = f.cue(cue, start, start + .055)
        ink = GOOD if i < 2 else BAD
        f.item(i + 3, _LEFT, y - 56, 48, bold=True, a=show)
        _bar(f, y, d["gaps"][i], scale, f.cue(cue, start, stop), ink, show)

    # Break the vertical guide at each label so that the dashes never
    # compete with the text. It passes through every bar on the same scale.
    for start, stop, alpha in ((301, 308, panel), (366, 424, panel), (484, 542, order),
                               (602, 660, metric), (674, 731, folds), (803, 873, control)):
        if not alpha:
            continue
        for yy in range(start, stop, 18):
            f.line((mx, yy), (mx, min(yy + 9, stop)), ACCENT, 3, .93 * alpha)

    # The two similar estimates at roughly seven degrees need distinct
    # lanes. Only y changes, so the viewer can still read the x coordinates.
    for i, gap in enumerate(d["gm_folds"]):
        a = f.cue(4, .12 + .058 * i, .20 + .058 * i)
        if not a:
            continue
        x, y = _LEFT + gap * scale, 676 + 30 * (i % 2)
        color = GOOD if gap < margin else BAD
        f.line((x, 643), (x, y), color, 2, .75 * a)
        f.dot((x, y), 13, BACKGROUND, a)
        f.dot((x, y), 10, color, a)
        f.dot((x, y), 11, TEXT, .9 * a, 1.6)

    # The simulated bar contracts on "the gap vanishes". Until the
    # collapse has finished, there is no numerical label or CI on this row.
    amount = f.cue(5, .61, .715)
    _bar(f, 829, d["sur_gap"], scale, amount, GOOD, f.cue(5, .61, .63),
         initial=d["gaps"][2, 0])
    f.item(7, _LEFT, 771, 48, GOOD, bold=True, a=f.cue(5, .715, .755))


def _illustration(f, prefix, opacity, split, straight, show_beads, error):
    if opacity <= 0:
        return
    z, curve, circle, theta, angles = straightening(f.d, prefix)
    step = len(curve) // len(theta)
    rgb = colours(f.d["theta"])
    initial = f.progress(0, f.at(2))
    scale = mix(mix(176, 194, ease(initial)), 154, split)
    left = np.array([mix(653, 356, split), 497])
    right = np.array([mix(653, 948, split), 497])
    pulse = .5 + .5 * sin(tau * (f.t / f.scene.duration * 6))
    f.halo(left, 356, "#254B78", .28 * opacity)
    f.points(z * scale + left, rgb, mix(5, 3.9, split), .67 * opacity)
    fitted = left + curve * scale
    f.path(fitted[::12], BACKGROUND, 10, .8 * opacity, True)
    f.path(fitted[::12], TEXT, 4, .98 * opacity, True)
    sweep(f, fitted, f.phase(2), f.cue(2) * (1 - show_beads) * opacity, 8)
    beads(f, fitted[::step], theta, mix(15, 11, split), show_beads * opacity)
    if split <= 0:
        return
    r = float(f.d[prefix + "length"]) / tau * scale
    alpha = split * opacity
    compass(f, right, r + 55, alpha)
    for v in unit(theta):
        f.line(right + (r - 20) * v, right + (r + 43) * v, GRID, 2., alpha)
    morph = right + mix(curve, circle, straight) * scale
    f.path(morph[::12], TEXT, 4.5, alpha, True)
    beads(f, morph[::step], theta, 11, alpha)
    errors(f, right, r + 29, theta, angles, error * alpha, 7 + pulse * 2.5)
    # Link each bead to its partner across the two views during the hold.
    cursor = (f.progress(f.at(5, .87), f.at(6, 1.)) if prefix else
              f.progress(f.at(3, .89), f.at(5, .10)))
    for j in range(len(theta)):
        emphasis = ease(1 - abs(cursor * len(theta) - j - .5)) * alpha * error
        for pos in (fitted[j * step], morph[j * step]):
            f.halo(pos, 47, TEXT, .48 * emphasis)
            f.dot(pos, 18, TEXT, emphasis, 3)


def _stage(f):
    split = f.cue(3, .23, .50)
    change = f.cue(5, .10, .39)
    # Cross-fade the two observed codes. Each individual curve morphs to a
    # circle of its own exact perimeter at the same pixels-per-unit scale.
    _illustration(f, "", 1 - change, split, f.cue(3, .48, .88),
                  f.cue(3, .0, .21), f.cue(3, .84, 1.))
    _illustration(f, "sur_", change, split, f.cue(5, .52, .86), 1., f.cue(5, .84, 1.))


def draw(f: Frame) -> None:
    """Keep the same quantitative overlay in 2-D and Blender versions."""
    if not f.blender:
        _stage(f)
    _gaps(f)
