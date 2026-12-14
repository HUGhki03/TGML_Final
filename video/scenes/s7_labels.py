"""Animated label-budget curves and the paired uncertainty at twelve labels."""
from functools import lru_cache
from math import ceil, floor, tau

import numpy as np
import skia

from video.overlay import Frame, GRID, ease, mix, unit
from video.style import ACCENT, ARM, BACKGROUND, PANEL, TEXT, TEXT_DIM


@lru_cache(maxsize=1)
def _ring_slots(capacity):
    """Space dots around the dial without implying measured angle coverage."""
    tracks = 8
    around = ceil(capacity / tracks)
    ring, slot = np.divmod(np.arange(capacity), around)
    angle = tau * (slot + .5 * (ring % 2)) / around
    offsets = unit(angle) * np.linspace(50, 81, tracks)[ring, None]
    # Light the most isolated available slot next, giving sparse and full
    # budgets the same footprint. Previously lit dots never have to move.
    dist = np.full(capacity, np.inf)
    order = np.empty(capacity, dtype=int)
    for i in range(capacity):
        j = order[i] = dist.argmax()
        dist = np.minimum(dist, np.sum((offsets - offsets[j]) ** 2, axis=1))
    return offsets[order]


def _windows(f, x, budget, position, alpha):
    """Light one dot per window. Show counts only at observed budgets."""
    if alpha <= 0:
        return
    offsets = _ring_slots(int(budget[-1]))
    i = min(int(position), len(x) - 2)
    p = position - i
    center = np.array([mix(x[i], x[i + 1], p), 225.])
    # The horizontal scale is logarithmic. Keep the ring tied to the
    # moving edge of the curve rather than advancing it on a second clock.
    count = int(round(np.exp(mix(np.log(budget[i]), np.log(budget[i + 1]), p))))
    f.dot(center, 66, GRID, .85 * alpha, 2)
    radius = np.interp(count, budget, (5.7, 4.4, 2.4, 1.65))
    f.points(offsets[:count] + center, np.full(count, int(ACCENT[1:], 16)), radius, alpha)
    if p == 0 or p == 1:
        f.text(str(budget[i + int(p)]), *center, 48, TEXT, align="center",
               bold=True, a=alpha)


def _paired_interval(f, bracket):
    # Subtracting the model bands would discard the pairing. The C3 interval
    # uses the archived paired bootstrap and has its own degree scale.
    # The pause before "But the uncertainty" ends 5.70 s into this cue.
    # Use the strip above the plot so neither curve runs under the inset.
    alpha = f.cue(1, .56, .60)
    if alpha <= 0:
        return
    margin = float(f.d["margin_deg"])
    left, right, y = 991, 1680, 201
    middle = (left + right) / 2
    point, lo, hi = left + (right - left) * f.d["benefit"] / (2 * margin)
    card = (560, 148, 1772, 303)
    f.rect(card, BACKGROUND, 24, alpha)
    f.rect(card, GRID, 24, alpha, 2)
    # Route the leader outside the measured series and above the verdict.
    f.path([bracket, (bracket[0], 326), (523, 326), (523, 166),
            (point, 166), (point, y)], ACCENT, 3, .78 * alpha)
    # Pulse the two ends of the leader in unison without moving the estimate.
    pulse = .5 - .5 * np.cos(tau * (f.t - f.at(1, .56)) / 2.1)
    for anchor in (bracket, (point, y)):
        f.halo(anchor, 26 + 25 * pulse, ACCENT, .78 * alpha * pulse)
    f.line((left, y), (right, y), GRID, 7, alpha)
    for x, value in ((left, 0), (right, 2 * margin)):
        f.line((x, y - 10), (x, y + 10), TEXT_DIM, 3, alpha)
        f.tick(f"{value:g}°", x, 263, 48, TEXT_DIM, align="center", a=alpha)
    f.line((middle, y - 24), (middle, y + 24), ACCENT, 5, alpha)
    f.tick(f.items[4], middle, 263, 48, ACCENT, align="center", bold=True, a=alpha)
    f.line((lo, y), (hi, y), TEXT, 6, alpha)
    for x in (lo, hi):
        f.line((x, y - 16), (x, y + 16), TEXT, 5, alpha)
    f.dot((point, y), 15, BACKGROUND, alpha)
    f.dot((point, y), 11, TEXT, alpha)
    f.item(5, 738, 231, 51, ACCENT, align="center", bold=True, a=alpha)


def _series(f, x, rows, edge, arm, alpha):
    if alpha <= 0:
        return
    color = ARM[arm]
    center, lo, hi = rows.T
    band = np.column_stack((np.r_[x, x[::-1]], np.r_[lo, hi[::-1]]))
    f.c.save()
    f.c.clipRect(skia.Rect.MakeLTRB(x[0] - 1, 300, edge, 790))
    f.path(band, color, 0, .30 * alpha)
    f.path(np.column_stack([x, center]), color, 8 if arm == "sup" else 6, alpha)
    f.c.restore()
    for xx, yy, lower, upper in zip(x, center, lo, hi, strict=True):
        if xx > edge + 1e-6:
            break
        f.line((xx, lower), (xx, upper), color, 4, alpha)
        for end in (lower, upper):
            f.line((xx - 9, end), (xx + 9, end), color, 3, alpha)
        # The last two series nearly coincide at high budgets. Nest the
        # smaller square inside the circle without shifting either estimate.
        if arm == "sup":
            f.dot((xx, yy), 16, color, alpha)
        elif arm == "hybrid":
            f.rect((xx - 9, yy - 9, xx + 9, yy + 9), color, 2, alpha)
        else:
            f.path([(xx, yy + 14), (xx - 14, yy - 10), (xx + 14, yy - 10)],
                   color, 0, alpha)


def draw(f: Frame) -> None:
    """Trace all models on a common log-budget scale with interval bands."""
    budget, scores = f.d["budgets"], f.d["budget"]
    left, right, top, bottom = 415, 1705, 317, 780
    x = left + (right - left) * np.log(budget / budget[0]) / np.log(budget[-1] / budget[0])
    tick = float(f.d["margin_deg"])
    low = floor(scores.min() / tick) * tick
    high = ceil(scores.max() / tick) * tick

    def y(v):
        return bottom - (bottom - top) * (v - low) / (high - low)

    # First trace the label-free model's calibrated rigid readout, then
    # return to the first budget for the two trained-with-labels models.
    rigid = sum(f.cue(0, a, b) for a, b in ((0, .24), (.33, .56), (.66, .89)))
    pair = sum(f.cue(2, a, b) for a, b in ((.02, .16), (.19, .32), (.34, .49)))
    position = rigid if f.t < f.at(1) else pair
    f.rect((80, 139, 1840, 922), PANEL, 24)
    f.text("error (°)", 124, 211, 50, bold=True)
    f.text("labeled windows", (left + right) / 2, 884, 50, TEXT_DIM, align="center")
    # Once the inset occupies the upper strip, keep the ring at the
    # twelve-label bracket until the final sweep takes over on the axis.
    ring = 1 - f.cue(0, .94, 1.) + f.cue(1, 0, .05) - f.cue(2, 0, .12)
    _windows(f, x, budget, rigid if f.t < f.at(1) else 0., ring)

    for value in np.arange(low, high + tick / 2, tick):
        yy = y(value)
        f.line((224, yy), (1770, yy), GRID, 2)
        f.tick(f"{value:g}°", 193, yy, 48, TEXT_DIM, align="right")
    for j, (xx, label) in enumerate(zip(x, budget, strict=True)):
        lit = abs(position - j) < 1e-6
        f.line((xx, top), (xx, bottom), GRID, 2, .70)
        f.line((xx, bottom), (xx, bottom + 10), TEXT_DIM)
        f.tick(str(label), xx, bottom + 42, 48, ACCENT if lit else TEXT,
               bold=lit, align="center")

    # The first segment reaches 48 before the agreement band appears.
    agree = f.cue(2, .19, .29)
    f.rect((x[1], 526, right + 33, bottom), ACCENT, 12, .105 * agree)
    f.item(6, (x[1] + right) / 2, 570, 54, ACCENT, align="center", bold=True,
           a=agree)

    curves = y(scores)
    pe = np.interp(pair, np.arange(len(x)), x)
    re = np.interp(rigid, np.arange(len(x)), x)
    sup, hybrid = f.cue(1, .28, .33), f.cue(1, .20, .25)
    _series(f, x, curves[2], re, "grae_rigid", 1.)
    _series(f, x, curves[0], pe, "sup", sup)
    _series(f, x, curves[1], pe, "hybrid", hybrid)

    # Attach labels where the three curves are well separated. The colours
    # of the leaders match the strokes and the text retains high contrast.
    first, second = curves[:2, 0, 0]
    key = f.cue(0, .55, .64)
    for index, start, end, color, a in (
        (2, (x[2], curves[2, 2, 0] - 15), (1300, 365), "#E597C6", key),
        (1, (left + 15, first - 9), (470, 360), "#69BFF5", sup),
        (0, (left + 9, second + 14), (470, 698), "#FF9957", hybrid),
    ):
        f.line(start, end, color, 4, a)
        f.item(index, end[0] + 13, end[1], 50, color, bold=True, a=a)

    amount = f.cue(1, .33, .43)
    xx = left - 51
    f.line((xx, first), (xx, mix(first, second, amount)), ACCENT, 5, amount)
    for yy in (first, second):
        f.line((xx, yy), (xx + 24, yy), ACCENT, 5, amount)
    f.item(3, xx - 21, (first + second) / 2 + 11, 54, ACCENT, align="right",
           bold=True, a=f.cue(1, .43, .48))
    _paired_interval(f, (xx, first))
