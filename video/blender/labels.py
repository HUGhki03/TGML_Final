"""Camera-tracked annotations for the unlabelled Cycles frames.

All positions and ink extents are in the shared 1080p canvas, with y down.
The pass replays the pure NumPy scene, so label changes never need Blender.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Mapping

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from video import style
from video.blender.motion import ease
from video.blender.outlook import vignette_end
from video.blender.shots import exposures
from video.timing import FPS, SceneTiming

FADE = 0.30
FONT = Path("/System/Library/Fonts/HelveticaNeue.ttc")
Point = tuple[float, float]
Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class Label:
    """One text block, its projected anchor and half-open pixel bounds."""

    text: str
    anchor: Point
    box: Box
    size: int
    color: str
    alpha: float
    leader: bool


@lru_cache(maxsize=32)
def _mask(text: str, size: int) -> Image.Image:
    # Match the overlay's regular Helvetica Neue face and fallback family.
    fallback = not FONT.is_file()
    if not fallback:
        font = ImageFont.truetype(str(FONT), size)
    else:
        from matplotlib import get_data_path

        path = Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf"
        font = ImageFont.truetype(str(path), size)
    lines = text.splitlines()
    boxes = [font.getbbox(line) for line in lines]
    width = max(r - l for l, _, r, _ in boxes)
    top = min(t for _, t, _, _ in boxes)
    bottom = max(b for _, _, _, b in boxes)
    spacing = round(size * 1.18)
    mask = Image.new("L", (width, bottom - top + spacing * (len(lines) - 1)))
    draw = ImageDraw.Draw(mask)
    for i, (line, (l, _, r, _)) in enumerate(zip(lines, boxes)):
        draw.text((round((width - r - l) / 2), spacing * i - top), line, 255, font=font)
    mask = mask.crop(mask.getbbox())
    if fallback:
        # DejaVu Sans runs about 14% wider on these labels. Match the
        # Helvetica Neue advance without reducing the height of the ink.
        mask = mask.resize((round(mask.width * .875), mask.height), Image.Resampling.LANCZOS)
    return mask


def _opacity(t: float, start: float, end: float) -> float:
    return ease(t, start, start + FADE) * (1 - ease(t, end - FADE, end))


def labels_for_frame(scene: SceneTiming, frame: int, data: Mapping) -> list[Label]:
    """Return annotations for one zero-based frame using its exact camera(s)."""
    anchors = {}
    for stage, _ in exposures(scene, frame, data):
        anchors.update({key: stage.project(p) for key, p in stage.anchors.items()})

    t = frame / FPS
    starts = [scene.local(i)[0] for i in range(len(scene.captions))]
    labels = []

    def add(key, text, offset, start, end, *, size=38, bright=False, leader=False):
        alpha = _opacity(t, start, end)
        if alpha <= 0 or key not in anchors:
            return
        anchor = anchors[key]
        x, y = anchor + offset
        w, h = _mask(text, size).size
        left, top = round(x - w / 2), round(y - h / 2)
        box = (left, top, left + w, top + h)
        x0, y0, x1, y1 = style.STAGE_3D
        if not (x0 < left and y0 < top and box[2] < x1 and box[3] < y1):
            raise ValueError(f"{scene.id} frame {frame}: {text!r} outside stage: {box}")
        color = style.TEXT if bright else style.TEXT_DIM
        labels.append(Label(text, tuple(anchor), box, size, color, alpha, leader))

    # Third version: captions carry the words, so the frames keep only the
    # few short tags a viewer needs to tell the objects apart.
    if scene.id == "s1_hook":
        units, cloud = starts[1:3]
        # Let the two discs separate before attaching the tag.
        add("units", "31 neurons", (0, 52), units + .17 * (cloud - units), cloud, size=48)

    elif scene.id == "s6_main":
        beads, hold, swap, pair = starts[3:7]
        # Lines without descenders need this size for 34 px of actual ink.
        size = 47
        under_ring = (0, 360)
        change = swap + .22 * (pair - swap)
        add("grae", "recorded cells", under_ring, starts[1], change, size=size, bright=True)
        add("surrogate_grae", "simulated cells", (0, 365),
            change, scene.duration, size=size, bright=True)
        add("grae", "recorded cells", under_ring, pair + .34 * (scene.local(6)[1] - pair),
            scene.duration, size=size, bright=True)

    elif scene.id == "s9_outlook":
        add("grae", "learned ring", (0, 314), 0, starts[2], size=48)
        add("ruler", "ruler", (0, 314), 0, starts[2], size=48)
        end = vignette_end(scene) - .18
        # Same onset as the dashed ring in outlook.py (half-way through caption 2).
        add("plan", "second animal", (0, 180),
            starts[2] + .50 * (starts[3] - starts[2]), end, size=48)
        add("ruler", "REM sleep", (0, 314), starts[3], end, size=48)
    return labels


def _leader(image: Image.Image, label: Label, scale: float) -> None:
    """Draw a fine antialiased line, stopping short of both ink and geometry."""
    x, y, r, b = label.box
    center = np.array([(x + r) / 2, (y + b) / 2])
    delta = center - label.anchor
    distance = np.linalg.norm(delta)
    direction = delta / distance
    edge = min((r - x) / abs(direction[0]), (b - y) / abs(direction[1])) / 2
    start = label.anchor + 9 * direction
    stop = center - (edge + 12) * direction
    left, top = np.floor(np.minimum(start, stop)).astype(int) - 3
    width, height = np.ceil(abs(stop - start)).astype(int) + 7
    mask = Image.new("L", (4 * width, 4 * height))
    line = (np.array([start, stop]) - [left, top]) * 4
    ImageDraw.Draw(mask).line(line.ravel().tolist(), round(210 * label.alpha), width=7)
    mask = mask.resize((round(width * scale), round(height * scale)), Image.Resampling.LANCZOS)
    image.paste(label.color, (round(left * scale), round(top * scale),
                             round(left * scale) + mask.width, round(top * scale) + mask.height),
                mask)


def draw_labels(image: Image.Image, labels: list[Label]) -> None:
    """Apply the annotation pass in place to a full-frame RGB image."""
    scale = image.height / style.HEIGHT
    for label in labels:
        if label.leader:
            _leader(image, label, scale)
        mask = _mask(label.text, label.size)
        box = tuple(round(v * scale) for v in label.box)
        if scale != 1:
            mask = mask.resize((box[2] - box[0], box[3] - box[1]), Image.Resampling.LANCZOS)
        if label.alpha < 1:
            mask = mask.point(lambda value: round(value * label.alpha))
        image.paste(label.color, box, mask)
