"""Return to the measured curve and a compass for the closing shot."""

from __future__ import annotations

from typing import Mapping

import numpy as np

from video import style
from video.blender.geometry import BG, WHITE, Z, Stage, mix, xyz
from video.blender.motion import TAU, ease, interval, sample_clip, unit_xy
from video.blender.shots import Layers, SLATE, STEEL, TICKS, _code, _needle
from video.timing import FPS, SceneTiming


def _ruler(stage, origin, radius):
    """The twelve true directions against which the measured beads are read."""
    stage.anchors["ruler"] = origin
    stage.disc(origin - 5 * Z, 1.33 * radius)
    for r in (0.31, 0.61, 0.85):
        stage.ring(origin - 2 * Z, r * radius, 0.82, SLATE, relief=0)
    ticks = 72
    spokes = xyz(unit_xy(TAU * np.arange(ticks) / ticks))
    major = np.arange(ticks) % (ticks // len(TICKS)) == 0
    inside = np.where(major, 1.055, 1.153)
    stage.segments(origin + radius * inside[:, None] * spokes,
                   origin + radius * 1.238 * spokes, np.where(major, 2.6, 1.0),
                   np.where(major[:, None], WHITE, STEEL))
    theta = TAU * np.arange(288) / 288
    stage.tube(origin + radius * xyz(unit_xy(theta)), 3.7, style.hd_color(theta),
               closed=True)
    stage.balls(origin + radius * xyz(unit_xy(TICKS)), 9.1, style.hd_color(TICKS),
                pearl=True)


def vignette_end(scene: SceneTiming) -> float:
    """End the vignettes by the credits, reserving at least 3.5 seconds."""
    return min(scene.local(4)[0], scene.duration - 3.5, scene.n_frames / FPS - 3.5)


def _plan(stage: Stage, amount: float) -> None:
    # These are open tubes with physical gaps. No points or directional
    # landmarks suggest observations from a second recording.
    center = stage.at(-257, -175, -240)
    stage.anchors["plan"] = center
    for start in np.arange(24) * TAU / 24:
        theta = start + np.linspace(0, 0.62 * TAU / 24, 9)
        path = center + (92 + 37 * amount) * xyz(unit_xy(theta))
        stage.tube(path, 3.8, mix(BG, STEEL, amount), sides=8, relief=0)


def outlook(scene: SceneTiming, frame: int, data: Mapping) -> Layers:
    """Introduce two plans, then return to the measured ring alone."""
    time = frame / FPS
    end = vignette_end(scene)
    exit_fade = ease(time, end - 0.76, end)
    # Orbit in elevation while the ruler is visible. Only the final solo
    # ring turns in azimuth, so the compass keeps the legend's orientation.
    yaw = 0.036 * ease(time, end, scene.duration)
    elevation = 1.03 + 0.32 * ease(time, 0, scene.local(3)[0])
    animal = interval(scene, frame, 2)
    lift = ease(animal, 0, 0.22) * (1 - ease(time, end - 0.25, end + 1.1))
    # The dashed ring waits for "so the next test is a second animal".
    outline = ease(animal, 0.50, 0.65)
    sleep = ease(interval(scene, frame, 3), 0.06, 0.73)
    settle = ease(time, end - 0.25, end + 1.1)
    # Dissolve the needle (including specular highlights and trail) while
    # keeping the same ruler. Dissolve the whole vignette at the credits.
    layers = []
    for awake, ruler, weight in (
        (True, True, (1 - sleep) * (1 - exit_fade)),
        (False, True, sleep * (1 - exit_fade)),
        (False, False, exit_fade),
    ):
        if not weight:
            continue
        stage = Stage(yaw, elevation)
        anchor = stage.at(-257 + 25 * settle, 25 + 146 * lift - 15 * settle)
        _code(stage, data, "grae", anchor, 164 - 46 * lift + 25 * settle, beads=1)
        if ruler:
            radius = 166 * np.linalg.norm(data["grae_circle"][0])
            center = stage.at(279, 25)
            _ruler(stage, center, radius)
        if awake:
            offsets = np.linspace(0, 3 * float(data["bin_s"]), 46)
            trace, _, _ = sample_clip(data, time - scene.local(0)[0] - offsets)
            _needle(stage, center, radius, trace, 1)
        if outline and ruler:
            _plan(stage, outline)
        layers.append((stage, weight))
    return layers
