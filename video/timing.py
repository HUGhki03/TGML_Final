"""Shared timeline of the video: when each scene and each caption starts.

Both render stages (2-D scenes and Blender scenes) import this module, so a
change in the narration moves every visual with it. Standard library and
PyYAML only, so it runs in `.venv` and in `.venv-video`.

A scene lasts ``lead_in + sum(caption seconds + gap) - gap + pauses + tail``.
Per-scene overrides in script.yaml: ``lead_in_s``, ``tail_s`` and
``pauses: {caption index: extra seconds after that caption}``.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
FPS = 30
LEAD_IN_S = 0.7   # silence before the first caption of a scene
GAP_S = 0.4       # silence between captions
TAIL_S = 0.9      # silence after the last caption of a scene


@dataclass(frozen=True)
class Caption:
    index: int
    text: str
    start: float      # seconds from the start of the video
    end: float        # start + audio duration
    file: str         # WAV path relative to the project root


@dataclass(frozen=True)
class SceneTiming:
    id: str
    section: str
    heading: str
    start: float
    end: float
    captions: tuple[Caption, ...]

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def first_frame(self) -> int:
        return round(self.start * FPS)

    @property
    def n_frames(self) -> int:
        # Frame counts are differences of rounded ends so scenes tile exactly.
        return round(self.end * FPS) - round(self.start * FPS)

    @property
    def key(self) -> str:
        """Changes whenever this scene's length or caption times change."""
        local = [(round(c.start - self.start, 3), round(c.end - self.start, 3)) for c in self.captions]
        return hashlib.sha256(repr((self.id, self.n_frames, local)).encode()).hexdigest()[:16]

    def local(self, index: int) -> tuple[float, float]:
        """Start and end of caption `index` in seconds from the scene start."""
        cap = self.captions[index]
        return cap.start - self.start, cap.end - self.start


def load_script(path: Path | None = None) -> dict:
    return yaml.safe_load((path or ROOT / "video" / "script.yaml").read_text())


def schedule(script: dict | None = None, durations: dict | None = None) -> list[SceneTiming]:
    """Timeline for every scene, from script.yaml and the synthesized audio."""
    script = script or load_script()
    if durations is None:
        durations = json.loads((ROOT / "video" / "cache" / "audio" / "durations.json").read_text())
    out: list[SceneTiming] = []
    t = 0.0
    for scene in script["scenes"]:
        rows = durations["scenes"][scene["id"]]
        if [r["text"] for r in rows] != list(scene["narration"]):
            raise SystemExit(f"audio for {scene['id']} is stale: run video/tts.py")
        pauses = {int(k): float(v) for k, v in (scene.get("pauses") or {}).items()}
        start = t
        t += float(scene.get("lead_in_s", LEAD_IN_S))
        caps = []
        for row in rows:
            caps.append(Caption(row["index"], row["text"], t, t + row["seconds"], row["file"]))
            t += row["seconds"] + GAP_S + pauses.get(row["index"], 0.0)
        t += float(scene.get("tail_s", TAIL_S)) - GAP_S
        out.append(SceneTiming(scene["id"], scene["section"], scene["heading"], start, t,
                               tuple(caps)))
    limit = float(script["meta"]["max_total_s"])
    if t > limit:
        raise SystemExit(f"video runs {t:.1f} s, over the {limit:.0f} s limit")
    return out


if __name__ == "__main__":
    for s in schedule():
        print(f"{s.id:14s} {s.start:6.1f} -> {s.end:6.1f}  ({s.duration:5.1f} s, {s.n_frames} frames)")
    print(f"total {schedule()[-1].end:.1f} s")
