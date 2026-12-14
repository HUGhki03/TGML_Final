"""Vector drawing, typography and common video chrome in 1080p coordinates."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from math import tau
import re
from typing import Sequence, TypeVar

import numpy as np
from PIL import Image
import skia

from video.compose import caption_parts
from video.style import (
    ACCENT, BACKGROUND, BAD, CAPTION_BAND, GOOD, HEIGHT, PANEL, SECTION_LABEL, SECTIONS,
    STAGE, TEXT, TEXT_COLUMN, TEXT_DIM, WIDTH, hd_color,
)
from video.timing import SceneTiming

GRID = "#334154"
_STAGE_BAND = STAGE[1], STAGE[3]
# Axis units are the sole exception to the ban on parenthetical notes.
_AXES = frozenset({
    "gap (°)", "error (°)", "labeled windows", "benefit of labels (°)",
    "error vs head (°)", "error vs decoy (°)", "decoy copies", "wake time (s)",
})
_VALUE = re.compile(r"[+−-]?\d+(?:\.\d+)?(?:°|%| s)?")
_MARKS = frozenset(("✓", "✗", "≠", "?", "×"))
Color = int | str
Point = tuple[float, float]
Box = tuple[float, float, float, float]
Coordinate = TypeVar("Coordinate", float, np.ndarray)


def clamp(x: float) -> float:
    """Limit a normalized animation coordinate to its interval."""
    return min(1., max(0., x))


def ease(x: float) -> float:
    """Ease into and out of a movement without overshooting the samples."""
    x = clamp(x)
    return x * x * (3 - 2 * x)


def mix(a: Coordinate, b: Coordinate, u: float) -> Coordinate:
    """Linearly interpolate scalars or arrays."""
    return a + u * (b - a)


def unit(theta: np.ndarray | float) -> np.ndarray:
    """Unit vectors (..., 2) in screen coordinates for angles in radians."""
    return np.stack((np.cos(theta), -np.sin(theta)), axis=-1)


def colours(theta: np.ndarray) -> np.ndarray:
    """Pack the shared cyclic head-direction colours as RGB integers."""
    rgb = np.rint(255 * hd_color(theta)).astype(np.int32)
    return rgb @ np.array([65536, 256, 1], np.int32)


def hd(theta: float) -> int:
    """One angle (radians) as packed RGB."""
    return int(colours(theta))


def fit_points(z: np.ndarray, center: Point, span: float) -> np.ndarray:
    """Fit all (..., 2) coordinates using one isotropic scale, keeping y up."""
    a = z.reshape(-1, 2)
    origin = (a.min(axis=0) + a.max(axis=0)) * .5
    return (z - origin) * (span / np.ptp(a, axis=0).max()) * (1, -1) + center


def _rgb(c: Color) -> int:
    return int(c[1:], 16) if isinstance(c, str) else int(c)


def _paint(c: Color, a: float = 1., stroke: float = 0.) -> skia.Paint:
    paint = skia.Paint(Color=(round(clamp(a) * 255) << 24) | _rgb(c), AntiAlias=True)
    if stroke:
        paint.setStyle(skia.Paint.kStroke_Style)
        paint.setStrokeWidth(stroke)
        paint.setStrokeCap(skia.Paint.kRound_Cap)
        paint.setStrokeJoin(skia.Paint.kRound_Join)
    return paint


@lru_cache(maxsize=256)
def _font(size: int, bold: bool, symbol: bool) -> skia.Font:
    style = skia.FontStyle.Bold() if bold else skia.FontStyle.Normal()
    family = "Arial Unicode MS" if symbol else "Helvetica Neue"
    face = skia.Typeface.MakeFromName(family, style)
    if face is None or face.unicharToGlyph(ord("✓" if symbol else "A")) == 0:
        face = skia.Typeface.MakeFromName("DejaVu Sans", style)
    font = skia.Font(face, size)
    font.setSubpixel(True)
    font.setEdging(skia.Font.Edging.kAntiAlias)
    return font


@lru_cache(maxsize=4096)
def _runs(text: str, size: int, bold: bool) -> tuple:
    out = []
    for run in re.split("([✓✗→])", text):
        if not run:
            continue
        font = _font(size, bold, run in ("✓", "✗", "→"))
        if 0 in font.textToGlyphs(run):
            raise ValueError(f"Missing glyph in {run!r}")
        box = skia.Rect()
        width = font.measureText(run, bounds=box)
        out.append((run, font, width, box))
    return tuple(out)


@lru_cache(maxsize=8192)
def measure(text: str, size: int, bold: bool = False) -> float:
    """Width in pixels at full resolution including symbol fallback."""
    return sum(run[2] for run in _runs(text, size, bold))


@lru_cache(maxsize=2048)
def ink_height(text: str, size: int, bold: bool) -> int:
    """Count painted rows at 1080p, excluding padding in font metric boxes."""
    # Measure opaque type once per string and face, independent of fades,
    # render scale and the colours of whatever is behind the actual label.
    pixels = np.zeros((size * 2, int(measure(text, size, bold)) + size, 4), np.uint8)
    surface = skia.Surface(pixels)
    canvas = surface.getCanvas()
    x = size * .5
    for run, font, width, _ in _runs(text, size, bold):
        canvas.drawString(run, x, size, font, _paint(TEXT))
        x += width
    rows = np.flatnonzero(pixels[:, :, 3].max(axis=1))
    return int(rows[-1] - rows[0] + 1) if rows.size else 0


@lru_cache(maxsize=4096)
def layout(text: str, size: int, width: float, lines: int, bold: bool,
           minimum: int = 30) -> tuple:
    """Fit and balance lines at or above the requested minimum pixel size."""
    for px in range(size, max(minimum, 30) - 1, -1):
        parts = []
        for paragraph in text.splitlines():
            words = paragraph.split()
            current = ""
            for word in words:
                plus = (current + " " + word).strip()
                if current and measure(plus, px, bold) > width:
                    parts.append(current)
                    current = word
                else:
                    current = plus
            parts.append(current)
        if len(parts) > lines or any(measure(p, px, bold) > width for p in parts):
            continue
        # Balance the two caption lines so neither ends in a short orphan.
        if len(parts) == 2 and "\n" not in text:
            words = text.split()
            choices = [(" ".join(words[:i]), " ".join(words[i:]))
                       for i in range(1, len(words))]
            parts = min(choices, key=lambda pair: max(measure(p, px, bold) for p in pair))
        return tuple(parts), px
    raise ValueError(f"Cannot fit {text!r} in {lines} lines at width {width}, "
                     f"minimum {minimum} px")


class Frame:
    """A single frame with scene-local time in seconds, data and guarded text."""

    def __init__(self, scene: SceneTiming, t: float, data: dict, items: list[str],
                 values: dict, meta: dict, scale: float, background: Image.Image | None) -> None:
        self.scene, self.t, self.d = scene, t, data
        self.items, self.v, self.meta = items, values, meta
        self.blender = background is not None
        self.shown: set[int] = set()
        self.boxes: list[tuple[Box, str]] = []
        self._zone = _STAGE_BAND
        self.stage_labels = 0
        self.min_ink = HEIGHT
        self._split: str | None = None
        w, h = round(WIDTH * scale), round(HEIGHT * scale)
        self.pixels = np.empty((h, w, 4), dtype=np.uint8)
        info = skia.ImageInfo.Make(w, h, skia.ColorType.kBGRA_8888_ColorType,
                                   skia.AlphaType.kPremul_AlphaType)
        self._surface = skia.Surface.MakeRasterDirect(info, self.pixels)
        self.c = self._surface.getCanvas()
        self.c.scale(scale, scale)
        if background is None:
            self.c.clear(0xff000000 | _rgb(BACKGROUND))
        else:
            if background.width * HEIGHT != background.height * WIDTH:
                raise ValueError(f"Expected 16:9 Blender frame, got {background.size}")
            image = background.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
            self.pixels[:] = np.frombuffer(image.convert("RGBA").tobytes("raw", "BGRA"),
                                           dtype=np.uint8).reshape(h, w, 4)

    def at(self, i: int, part: float = 0.) -> float:
        """Time in seconds at fraction part of the given narration cue."""
        return mix(*self.scene.local(i), part)

    def phase(self, i: int) -> float:
        """Elapsed fraction of a caption's spoken duration."""
        start, end = self.scene.local(i)
        return clamp((self.t - start) / (end - start))

    def cue(self, i: int, start: float = 0., end: float = .15) -> float:
        """Narration-linked reveal between two fractions of caption i."""
        return ease((self.phase(i) - start) / (end - start))

    def progress(self, start: float, end: float) -> float:
        """Elapsed fraction between scene-local times in seconds."""
        return clamp((self.t - start) / (end - start))

    def rect(self, box: Box, fill: Color = PANEL, r: float = 0.,
             a: float = 1., stroke: float = 0.) -> None:
        """Rounded rectangle in left, top, right, bottom coordinates."""
        if a > 0 and box[2] > box[0] and box[3] > box[1]:
            self.c.drawRoundRect(skia.Rect.MakeLTRB(*box), r, r, _paint(fill, a, stroke))

    def line(self, p: Point, q: Point, color: Color, w: float = 2.,
             a: float = 1.) -> None:
        """Rounded line segment."""
        if a > 0:
            self.c.drawLine(*p, *q, _paint(color, a, w))

    def path(self, pts: Sequence, color: Color, w: float = 2., a: float = 1.,
             closed: bool = False) -> None:
        """Polyline or filled polygon (w=0)."""
        if len(pts) > 1 and a > 0:
            vertices = pts.tolist() if isinstance(pts, np.ndarray) else pts
            path = skia.Path()
            path.addPoly([tuple(p) for p in vertices], closed or not w)
            self.c.drawPath(path, _paint(color, a, w))

    def dot(self, p: Point, r: float, color: Color, a: float = 1.,
            w: float = 0.) -> None:
        """Disk or circle with a positive stroke width."""
        if a > 0 and r > 0:
            self.c.drawCircle(*p, r, _paint(color, a, w))

    def halo(self, p: Point, r: float, color: Color, a: float = 1.) -> None:
        """Feather a marker's light without blurring data coordinates."""
        if a <= 0 or r <= 0:
            return
        rgb = _rgb(color)
        shader = skia.GradientShader.MakeRadial(
            tuple(p), r, [(round(255 * clamp(a)) << 24) | rgb, rgb])
        self.c.drawCircle(*p, r, skia.Paint(Shader=shader))

    def points(self, pts: np.ndarray, rgb: np.ndarray, r: float,
               a: float = 1.) -> None:
        """Draw every (n, 2) point in input order with its own colour."""
        if a <= 0:
            return
        paint = skia.Paint(AntiAlias=True)
        alpha = round(255 * clamp(a)) << 24
        draw = self.c.drawCircle
        for (x, y), col in zip(pts.tolist(), rgb.tolist(), strict=True):
            paint.setColor(alpha | col)
            draw(x, y, r, paint)

    def arrow(self, p: Point, q: Point, color: Color, w: float = 5.,
              a: float = 1.) -> None:
        """Arrow with a triangular tip."""
        direction = np.subtract(q, p, dtype=float)
        direction /= max(.001, np.linalg.norm(direction))
        tip = q - direction * w * 3.4
        side = direction[::-1] * (1, -1) * w * 1.45
        self.line(p, tip, color, w, a)
        self.path([q, tip - side, tip + side], color, 0, a)

    @property
    def _end_card(self) -> bool:
        return self.scene.id == "s9_outlook" and self.t >= self.at(4)

    def _check_label(self, text: str, tick: bool) -> None:
        """Count whole short labels, including those laid out over two lines."""
        label = " ".join(text.split())
        if self._end_card and label in (self.meta.get(k) for k in
                                        ("title", "author", "course", "repo")):
            return
        if len(text) > 30 or len(label.split()) > 4:
            raise ValueError(f"{self.scene.id}: keep stage labels short (4 words, 30 characters): "
                             f"{text!r}")
        axis = label in _AXES
        item = label in self.items or (self._split is not None and label in self._split)
        if not (axis or item or label in _MARKS or _VALUE.fullmatch(label)) or (
            not axis and (re.search(r"[()\[\]]|\b(?:one fit|fold \d+|schematic|post hoc)\b",
                                    label, re.I) or label.endswith((".", "!")))
        ):
            raise ValueError(f"{self.scene.id}: unexpected stage text {text!r}")
        if not tick and self._split is None:
            if self.stage_labels >= 8:
                raise ValueError(f"{self.scene.id} {self.t:.3f}s: more than eight stage labels")
            self.stage_labels += 1

    def _guard(self, box: Box, text: str) -> None:
        x0, y0, x1, y1 = box
        if x0 < 0 or x1 > WIDTH or y0 < self._zone[0] or y1 > self._zone[1]:
            raise ValueError(f"{self.scene.id} {self.t:.2f}s: {text!r} outside "
                             f"its band {self._zone}: {box}")
        if self._zone == _STAGE_BAND:
            if x0 < STAGE[0] or x1 > STAGE[2]:
                raise ValueError(f"{self.scene.id}: {text!r} outside the stage: {box}")
        if self.blender and self._zone == _STAGE_BAND:
            left, top, right, bottom = TEXT_COLUMN
            # After the ruler dissolves the solo ring occupies the left side.
            if self._end_card:
                left, right = 720, 1840
            if x0 < left or x1 > right or y0 < top or y1 > bottom:
                raise ValueError(f"{self.scene.id} {self.t:.2f}s: {text!r} outside "
                                 f"the Blender text column or reserved area: {box}")
        for (l, top, r, bottom), other in self.boxes:
            if x0 < r and x1 > l and y0 < bottom and y1 > top:
                raise ValueError(f"{self.scene.id} {self.t:.2f}s: {text!r} overlaps "
                                 f"{other!r}: {box} vs {(l, top, r, bottom)}")
        self.boxes.append((box, text))

    def text(self, text: str, x: float, y: float, size: int, color: Color = TEXT,
             *, width: float = WIDTH, lines: int = 1, align: str = "left",
             bold: bool = False, a: float = 1., leading: float = 1.18,
             minimum: int = 30, _tick: bool = False) -> None:
        """Set a vertically centred text block and check actual ink extents."""
        if a <= 0:
            return
        if _tick and not _VALUE.fullmatch(text):
            raise ValueError(f"Expected a numeric axis tick, got {text!r}")
        if self._zone == _STAGE_BAND:
            self._check_label(text, _tick)
        parts, px = layout(text, size, width, lines, bold, minimum)
        baseline = y + px * (.34 - (len(parts) - 1) * leading / 2)
        paint = _paint(color, a)
        for line in parts:
            if self._zone == _STAGE_BAND or _tick:
                height = ink_height(line, px, bold)
                if height < 34:
                    raise ValueError(f"{self.scene.id}: {line!r} has only {height} px of ink")
                self.min_ink = min(self.min_ink, height)
            left = x - {"left": 0, "center": .5, "right": 1}[align] * measure(line, px, bold)
            cursor, bounds = left, []
            for run, font, advance, box in _runs(line, px, bold):
                ink = _paint(GOOD if run == "✓" else BAD, a) if run in ("✓", "✗") else paint
                self.c.drawString(run, cursor, baseline, font, ink)
                bounds.append((cursor + box.left(), baseline + box.top(),
                               cursor + box.right(), baseline + box.bottom()))
                cursor += advance
            if bounds:
                self._guard((min(b[0] for b in bounds), min(b[1] for b in bounds),
                             max(b[2] for b in bounds), max(b[3] for b in bounds)), line)
            baseline += leading * px

    def tick(self, text: str, *args, **kwargs) -> None:
        """Draw a numeric tick, exempt only from the label count."""
        self.text(text, *args, _tick=True, **kwargs)
        if text in self.items and kwargs.get("a", 1.) >= .95:
            self.shown.add(self.items.index(text))

    def item(self, i: int, *args, breaks: tuple[str, ...] = (), **kwargs) -> None:
        """Set an exact script item with optional breaks at existing spaces."""
        item = self.items[i]
        for token in breaks:
            item = item.replace(token + " ", token + "\n")
        self.text(item, *args, minimum=34, **kwargs)
        if kwargs.get("a", 1.) >= .95:
            self.shown.add(i)

    @contextmanager
    def split_item(self, i: int, a: float = 1.) -> Iterator[str]:
        """Verify the text actually drawn across multiple positions or styles."""
        first = len(self.boxes)
        if a > 0:
            self._check_label(self.items[i], False)
        self._split = self.items[i]
        try:
            yield self.items[i]
        finally:
            self._split = None
        if a >= .95:
            visible = " ".join(line for _, line in self.boxes[first:])
            if visible != self.items[i]:
                raise ValueError(f"Incomplete script item {i} in {self.scene.id}: {visible!r}")
            self.shown.add(i)

    def wheel(self, center: Point, radius: float, size: int = 45, *,
              a: float = 1., direction: bool = True) -> None:
        """Draw a cyclic key with four ticks and a single angular origin."""
        x, y = center
        half = min(10., radius / 10)
        points = _WHEEL * radius + center
        for p, c in zip(points, _WHEEL_COLORS, strict=True):
            self.dot(p, half, c, a)
        # Repaint the cardinal hue after its neighbours, leaving the rim intact.
        tick_end = radius + half + (11 if direction else 22)
        for j in range(0, len(points), len(points) // 4):
            self.dot(points[j], half, _WHEEL_COLORS[j], a)
            v = _WHEEL[j]
            self.line(center + (radius + half + 4) * v, center + tick_end * v,
                      TEXT, 3 if direction else 5, a)
        self.tick("0°", x + tick_end + 16, y, size, a=a)
        if direction:
            arc = center + .59 * radius * unit(np.linspace(.06, 1.49, 24))
            self.path(arc[:-6], TEXT, 3, a)
            self.arrow(arc[-10], arc[-1], TEXT, 3, a)

    def credits(self) -> None:
        """Fade up the address as the last spoken caption begins."""
        if not self._end_card:
            raise ValueError("Credits begin with the final caption")
        a = ease(self.progress(self.at(4), self.at(4) + .4))
        x, width = 758, 1060
        self.line((x, 219), (x + 112, 219), ACCENT, 6, a)
        self.text(self.meta["title"], x, 347, 74, bold=True, width=width, lines=2, a=a)
        self.text(self.meta["author"], x, 523, 56, bold=True, a=a)
        self.text(self.meta["course"], x, 641, 46, TEXT_DIM, width=width, lines=2, a=a)
        self.item(self.items.index(self.meta["repo"]), x, 807, 50, ACCENT, width=width, a=a)

    def chrome(self, position: int, total: int, wheel: bool) -> None:
        """Draw the rubric navigation, advancing line, heading and caption."""
        self._zone = 0, STAGE[1]
        self.rect((0, 0, WIDTH, 7), GRID)
        advance = (position + self.t / self.scene.duration) / total
        self.rect((0, 0, WIDTH * advance, 7), ACCENT)
        for i, section in enumerate(SECTIONS):
            lit = section == self.scene.section
            self.text(SECTION_LABEL[section], 80 + (i + .5) * 1400 / len(SECTIONS),
                      33, 38, ACCENT if lit else TEXT_DIM, bold=lit, align="center")
        self.text(self.scene.heading, STAGE[0], 90, 54, bold=True,
                  width=1340 if wheel else 1760, a=1 - ease(self.progress(3., 3.4)))
        if wheel:
            self.wheel((1765, 66), 36)
        self._zone = CAPTION_BAND[1], HEIGHT
        self.rect(CAPTION_BAND, PANEL, a=.92)
        self.line((80, 940), (1840, 940), GRID)
        now = self.scene.start + self.t
        for cap in self.scene.captions:
            if cap.start <= now < cap.end:
                part = next(p for p in caption_parts(cap) if now < p.end)
                self.text(part.text, WIDTH / 2, 1009, 42, width=1832, lines=2,
                          align="center", leading=1.20, minimum=42)
                break


_ANGLES = np.linspace(0, tau, 160, endpoint=False)
_WHEEL = unit(_ANGLES)
_WHEEL_COLORS = colours(_ANGLES)
