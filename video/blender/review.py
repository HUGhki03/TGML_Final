"""Check Blender frame pairs and tile 24 evenly spaced stages for review."""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from video import style
from video.blender.labels import Label, labels_for_frame
from video.blender.motion import preview_indices
from video.blender.render import CACHE, DATA, SCENES
from video.timing import FPS, SceneTiming, schedule


@lru_cache(maxsize=3)
def _background(size):
    return Image.new("RGB", size, style.BACKGROUND)


def check_frame(image: Image.Image, raw: Image.Image, labels: list[Label]) -> None:
    """Check actual PNG pixels, including the parts hidden by overlaid type."""
    if raw.size != image.size or image.width * 9 != image.height * 16:
        raise ValueError("Unmatched frame dimensions")
    scale = image.height / style.HEIGHT
    stage = tuple(round(v * scale) for v in style.STAGE_3D)
    bounds = ImageChops.difference(image, _background(image.size)).getbbox()
    if not bounds or max(v[1] for v in raw.getextrema()) < 140:
        raise ValueError("Empty frame")
    if (bounds[0] < stage[0] or bounds[1] < stage[1]
            or bounds[2] > stage[2] or bounds[3] > stage[3]):
        raise ValueError(f"Pixels outside stage: {bounds}")
    boxes = []
    for label in labels:
        box = tuple(round(v * scale) for v in label.box)
        x, y, r, b = box
        if any(x < right and r > left and y < low and b > high
               for left, high, right, low in boxes):
            raise ValueError(f"Label collision: {label.text}")
        boxes.append(box)
        below = raw.crop(box)
        # Allow soft bloom. No bright point, tick or pillar belongs behind
        # the letters, including in the spaces between words.
        if max(v[1] for v in below.getextrema()) > 100:
            raise ValueError(f"Label covers geometry: {label.text}")
        if label.alpha > .5 and not ImageChops.difference(image.crop(box), below).getbbox():
            raise ValueError(f"Label missing: {label.text}")


def review(scene: SceneTiming, data: dict, all_frames: bool) -> Path:
    """Write a contact sheet from the current published frames, in time order."""
    folder = CACHE / scene.id
    meta = json.loads((folder / "meta.json").read_text())
    if not (meta["complete"] and meta["labels"] and meta["timing_key"] == scene.key
            and meta["n_frames"] == scene.n_frames and meta["fps"] == FPS):
        raise ValueError(f"Incomplete or stale cache for {scene.id}")
    sample = {int(i): k for k, i in enumerate(preview_indices(scene.n_frames, 24))}
    sheet = Image.new("RGB", (4 * 486, 6 * 338), "#243042")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=14)
    frames = range(scene.n_frames) if all_frames else sample
    for i in frames:
        name = f"frame_{i:05d}.png"
        with Image.open(folder / name) as image, Image.open(folder / "raw" / name) as raw:
            try:
                check_frame(image, raw, labels_for_frame(scene, i, data))
            except ValueError as exc:
                raise ValueError(f"{scene.id} {name}: {exc}") from exc
            if i in sample:
                x, y = sample[i] % 4 * 486 + 3, sample[i] // 4 * 338 + 3
                crop = tuple(round(v * image.height / style.HEIGHT) for v in style.STAGE_3D)
                tile = image.crop(crop).resize((480, 332), Image.Resampling.LANCZOS)
                sheet.paste(tile, (x, y))
                draw.text((x + 5, y + 3), f"{i:04d}", font=font, fill="#8E9EB9")
    target = CACHE / "qa" / f"{scene.id}_labels.jpg"
    target.parent.mkdir(exist_ok=True)
    sheet.save(target, quality=95, subsampling=0)
    print(f"{scene.id}: {len(frames)} pairs checked, 24 frames tiled in {target}", flush=True)
    return target


def main() -> None:
    """Review one completed scene or all three scenes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENES)
    parser.add_argument("--all-frames", action="store_true", help="Check every raw/labelled pair")
    args = parser.parse_args()
    with np.load(DATA, allow_pickle=False) as archive:
        data = dict(archive)
    for scene in schedule():
        if scene.id in SCENES and (not args.scene or scene.id == args.scene):
            review(scene, data, args.all_frames)


if __name__ == "__main__":
    main()
