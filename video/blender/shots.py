"""Stage the three data-driven shots. No Blender or training imports here."""

from __future__ import annotations

from typing import Mapping

import numpy as np

from video import style
from video.blender.geometry import BG, GOLD, WHITE, Z, Stage, mix, xyz
from video.blender.motion import (
    TAU, ease, hook_cues, interval, main_cues, sample_clip, unit_xy,
)
from video.timing import FPS, SceneTiming

STEEL = np.array([0.38, 0.50, 0.66])
SLATE = np.array([0.15, 0.21, 0.30])
TAIL = np.full(3, 0.32)
TICKS = np.arange(12) * TAU / 12
Layers = list[tuple[Stage, float]]


def _needle(stage, origin, radius, trace, fade):
    """A solid, faceted compass arrow and a time-ordered trail at its tip."""
    angle = trace[0]
    hue = style.hd_color(angle)
    forward = xyz(unit_xy(angle))
    side = np.cross(Z, forward)
    center = origin + Z * radius * 0.046
    # Separate facets along the central ridge of a double-ended needle.
    for sign, length, tint in [(1, 0.76, hue), (-1, 0.26, TAIL)]:
        tip = center + sign * length * radius * forward
        root = center + sign * 0.01 * radius * forward
        ridge = root + radius * Z * 0.085
        both = radius * 0.115 * side
        verts = np.array([root - both, ridge, root + both, root - 0.026 * radius * Z])
        # Shade the facets by value. White specular light at the ridge
        # used to make the violet/teal transition look almost neutral.
        shades = np.array([0.72, 1.0, 0.88, 0.42])[:, None] * tint
        stage.surface(np.stack([verts, np.broadcast_to(tip, verts.shape)]),
                      mix(BG, np.stack([shades, np.broadcast_to(tint, verts.shape)]), fade))
    stage.balls(center + radius * Z * 0.082, 0.077 * radius,
                mix(BG, SLATE, fade), pearl=True)
    stage.balls(center + radius * Z * 0.151, radius * 0.032,
                mix(BG, WHITE, fade), pearl=True)
    age = np.linspace(1, 0, len(trace))
    trail = origin + radius * xyz(unit_xy(trace) * 0.815, 0.022 + 0.025 * age)
    stage.balls(trail, radius * (0.002 + 0.024 * age),
                mix(SLATE * 0.68, style.hd_color(trace), (age ** 1.4 * fade)[:, None]))
    stage.balls(trail[0], 0.033 * radius, mix(BG, hue, fade))


def _arena(stage, origin, size, trace, fade):
    stage.anchors["dial"] = origin + size * xyz(unit_xy(stage.yaw - np.pi / 2), -0.046)
    stage.disc(origin, size, fade)
    # The four colour anchors on this compass use the same angular origin
    # as the arrow and the neural preferred directions.
    angle = TAU * np.arange(72) / 72
    cardinal = np.arange(len(angle)) % 6 == 0
    ticks = xyz(unit_xy(angle))
    inner = np.where(cardinal, 0.877, 0.934)
    ink = np.where(cardinal[:, None], style.hd_color(angle), STEEL)
    stage.segments(origin + size * (inner[:, None] * ticks + Z * 0.009),
                   origin + size * (0.974 * ticks + Z * 0.009),
                   np.where(cardinal, 0.008, 0.0033) * size, mix(BG, ink, fade))
    for r, tone in [(0.815, SLATE), (0.58, SLATE * 0.8), (0.23, SLATE)]:
        stage.ring(origin, size * r, size * 0.002, mix(BG, tone, fade), relief=0)
    _needle(stage, origin, size, trace, fade)


def _unit_radii(theta):
    # Do not jitter close directions. A few are less than one degree apart.
    # Use concentric mounting lanes at their exact angles, in NWB unit order.
    radii = np.zeros(len(theta))
    for i, a in enumerate(theta):
        separation = np.abs(np.angle(np.exp(1j * (a - theta[:i]))))
        for r in (0.78, 0.89, 0.67, 0.56):
            if not np.any((separation < 0.125) & (radii[:i] == r)):
                radii[i] = r
                break
        if radii[i] == 0:
            raise ValueError("More coincident directions than available mounting lanes")
    return radii


def pillar_color(directions: np.ndarray, level: np.ndarray) -> np.ndarray:
    """Return (n, 3) sRGB for (n,) preferred radians and relative heights."""
    return style.hd_color(directions) * (0.65 + 0.35 * np.sqrt(level))[..., None]


def _units(stage, origin, size, directions, counts, max_count, fade):
    stage.anchors["units"] = origin + size * xyz(unit_xy(stage.yaw - np.pi / 2), -0.046)
    stage.disc(origin, size, fade)
    radii = _unit_radii(directions)
    for r in np.unique(radii):
        stage.ring(origin, size * r, size * 0.003, mix(BG, SLATE * 1.5, fade), relief=0)
    # A shared square-root display scale follows the model input transform.
    # Between count windows, only motion is interpolated.
    level = counts / max_count
    color = style.hd_color(directions)
    foot = origin + size * xyz(radii[:, None] * unit_xy(directions), 0.0)
    crown = foot + (size * (0.038 + level))[:, None] * Z
    tint = mix(BG, pillar_color(directions, level), fade)
    stage.segments(foot, crown, size * 0.031, tint, sides=12, relief=0.28)
    stage.balls(crown, size * (0.035 + 0.011 * level), tint, pearl=True)
    stage.balls(foot, 0.039 * size, mix(BG, color * 0.62, fade))


def _tracking_marker(stage, pos, hue, size):
    # The sphere is at the actual state. A sight on its camera ray stays
    # visible as other samples pass in front of it during the orbit.
    stage.balls(pos, size * 0.73, hue, pearl=True)
    sight = pos + stage.eye * 1150
    stage.ring(sight, size, size * 0.195, BG, face_camera=True, steps=52, relief=0)
    stage.ring(sight + stage.eye * (size * 0.18), size, size * 0.088,
               WHITE * 1.17, face_camera=True, steps=52, relief=0)
    stage.balls(sight, size * 0.28, WHITE * 1.25)


def _cloud(stage, data, trace, states, yaw, focus, size, fade):
    # A smooth dolly follows the oblique extent of PC1–3 with one isotropic
    # scale, including all outliers. Depth attenuation leaves every hue intact.
    stage.anchors["cloud"] = focus
    pivot = stage.at(0.55 - 1.1 * yaw + 0.9 * yaw**2, 0.27 - 1.9 * yaw)
    xyz_pc = focus + size * (data["pca"] - pivot)
    depth = data["pca"] @ stage.eye
    brightness = 0.77 + 0.26 * (depth - depth.min()) / np.ptp(depth)
    radius = (3.95 + 0.006 * size) * (0.41 + 0.59 * fade)
    stage.balls(xyz_pc, radius, mix(BG, style.hd_color(data["pca_theta"]),
                                   fade * brightness[:, None]))
    path = focus + size * (states - pivot)
    if fade > 0:
        age = np.linspace(1, 0, len(path))
        stage.balls(path, (2.2 + 4.1 * age) * fade,
                    mix(BG, mix(style.hd_color(trace), WHITE, 0.48), fade * age[:, None]))
        _tracking_marker(stage, path[0], style.hd_color(trace[0]), 21 * fade)


def _hook(scene, frame, data):
    c = hook_cues(scene, frame)
    time = frame / FPS
    title = ease(time, 0, scene.local(0)[0])
    pan = ease(time, scene.local(2)[0], scene.duration)
    drift = ease(interval(scene, frame, 1), 0.26, 1)
    yaw = (-0.60 + 0.31 * title + 0.29 * c.intro - 0.28 * c.pair
           - 0.09 * drift + 0.65 * pan)
    elevation = (0.87 + 0.11 * title + 0.28 * c.intro - 0.52 * c.pair
                 + 0.18 * c.stack + 0.16 * pan)
    stage = Stage(yaw, elevation)
    now = time - scene.local(0)[0]
    # A three-window history on the same 200 ms clock for both instruments.
    offsets = np.linspace(0, 3 * float(data["bin_s"]), 46)
    # Interpolate the display heights between windows. Applying the square
    # root after interpolation would give an abrupt leap at a zero count.
    levels = np.sqrt(data["clip_counts"])
    theta, count, state = sample_clip(dict(data, clip_counts=levels), now - offsets)
    title_blend = 0 < c.intro < 1
    # Clear the lower caption space horizontally before the little unit
    # disc finishes descending. The cloud then appears in the free bay.
    land = ease(c.stack, 0.02, 0.61)
    cloud_opacity = 1 if c.intro < 1 else ease(c.stack, 0.48, 1)
    layers = []
    if cloud_opacity:
        docked = land * (1 - c.finale)
        # Leave two lines of clear space below the most extreme PC sample.
        focus = stage.at(168 * docked, 38)
        size = (74 - 6 * docked) * (0.70 + 0.30 * c.cloud)
        _cloud(stage, data, theta, state, yaw, focus, size, cloud_opacity)
    if title_blend:
        # A dissolve, rather than overlapping two opaque instruments. In
        # particular the PC marker must never be drawn on the compass.
        layers.append((stage, 1 - c.intro))
        stage = Stage(yaw, elevation)
    lift = ease(c.stack, 0, 0.6)
    travel = ease(c.pair, 0, 0.78)
    emerge = ease(c.pair, 0.07, 1)
    retract = 1 - c.finale
    if c.arena:
        pos = stage.at(-299 * travel - 108 * lift, 182 * lift, 700)
        size = (340 - 109 * travel - 87 * lift) * (0.7 + 0.3 * c.intro) * retract
        _arena(stage, pos, size, theta, retract)
    if emerge * retract > 0:
        pos = stage.at(262 - 669 * land, -46 - 150 * lift, 700)
        size = (274 - 126 * lift) * emerge * retract
        _units(stage, pos, size, data["preferred"], count[0],
               levels.max(), c.units)
    layers.append((stage, c.intro if title_blend else 1))
    return layers


def _oriented(data, name):
    # Fix the arbitrary orientation of each 2-D latent basis by a single
    # orthogonal transform. Points and curve get exactly the same rigid
    # transform. No scaling between fits, and no interpolation of raw codes.
    center = data[name + "_coefs"][0]
    curve = data[name + "_curve"] - center
    dest = data[name + "_circle"]
    left, _, right = np.linalg.svd(curve.T @ dest)
    basis = left @ right
    return (data[name + "_code"] - center) @ basis, curve @ basis, dest


def _reference(stage, name, center, radius, alpha, angles, errors, scale):
    radial = xyz(unit_xy(TICKS))
    tick_color = mix(BG, WHITE, alpha)
    stage.ring(center, radius * 1.185, 1.95 * scale, mix(BG, STEEL, alpha))
    stage.segments(center + radius * 1.108 * radial, center + radius * 1.239 * radial,
                   2.9 * scale, tick_color)
    stage.balls(center + radius * 1.239 * radial, 4.4 * scale * alpha,
                mix(BG, style.hd_color(TICKS), alpha), pearl=True)
    stage.anchors[name + "_tick"] = center + radius * 1.239 * radial[1]
    if errors <= 0:
        return
    # A radial leader ends on a concentric track. Only the short angular
    # segment represents error, with no exaggeration even for tiny misses.
    phase = angles[::len(angles) // len(TICKS)]
    direction = xyz(unit_xy(phase))
    a = center + radius * direction
    b = center + radius * 1.111 * direction
    stage.segments(a, b, 1.65 * scale, mix(BG, WHITE, errors))
    arc_color = mix(BG, GOLD, errors)
    for index, (bead, tick) in enumerate(zip(phase, TICKS)):
        delta = np.angle(np.exp(1j * (tick - bead)))
        if abs(delta) < 1e-10:
            continue
        path = bead + np.linspace(0, delta * errors, 24)
        arc = center + radius * 1.111 * xyz(unit_xy(path))
        if index == 5:  # the clear upper-left arc, ending at the 150° tick
            stage.anchors[name + "_arc"] = (arc[11] + arc[12]) / 2
        stage.tube(arc, 3.5 * scale, arc_color, sides=8, relief=0.12)


def _code(stage, data, name, center, scale, straight=0, beads=0, errors=0,
          marker=0, sweep=0, fade=1):
    z, curve, dest = _oriented(data, name)
    stage.anchors[name] = center
    size = scale / 260
    points = center + scale * xyz(z, -0.043)
    # The code never moves during straightening. Dim the ground layer as
    # the lifted conditional-mean tube takes over the explanation.
    power = (0.92 - 0.77 * straight) * fade
    stage.balls(points, 4.1 * size, mix(BG, style.hd_color(data["code_theta"]), power))
    # 432 equal parameter steps on X2's grid include all twelve exact beads.
    # The map itself uses all 4320 nodes, including the last-to-first cell.
    grid = data["theta_grid"]
    stride = len(grid) // 432
    nodes = mix(curve, dest, straight)
    path = center + scale * xyz(nodes[::stride])
    stage.anchors[name + "_curve"] = path[round(len(path) * 11 / 12)]
    hue = style.hd_color(grid[::stride])
    bead_pos = center + scale * xyz(nodes[::len(grid) // len(TICKS)])
    stage.tube(path, 6.2 * size, mix(BG, hue, fade), closed=True, sides=12, relief=0.48)
    stage.tube(path + 5.3 * size * Z, 1.65 * size,
               mix(BG, mix(hue, WHITE, 0.77), fade), closed=True, sides=6, relief=0)
    if marker:
        # Interpolate along the densely sampled Fourier curve at the current
        # parameter, including the final interval across the seam.
        f = len(nodes) * sweep
        k = int(f)
        p = mix(nodes[k % len(nodes)], nodes[(k + 1) % len(nodes)], f - k)
        _tracking_marker(stage, center + scale * xyz(p), style.hd_color(TAU * sweep),
                         24 * marker * size)
    if straight:
        _reference(stage, name, center, np.linalg.norm(dest[0]) * scale,
                   ease(straight, 0.34, 0.97) * fade, data[name + "_angles"],
                   errors * fade, size)
    if beads:
        # Exact landmarks on the tube. A narrow contrasting bezel makes
        # their spacing readable over dense points of a similar colour.
        colors = style.hd_color(TICKS)
        for p in bead_pos:
            stage.ring(p + 1.8 * size * stage.eye, 16.9 * size * beads, 2.5 * size * beads,
                       mix(BG, WHITE, 0.8 * fade), face_camera=True, steps=32)
        stage.balls(bead_pos, 15.1 * size * beads, mix(BG, colors, fade), pearl=True)


def _main(scene, frame, data):
    c = main_cues(scene, frame)
    time = frame / FPS
    orbit = time / scene.duration
    # Finish the azimuth move before the ruler arrives. Keep the tilt
    # moving slowly, with +x (amber) right and +y (rose) up throughout
    # both reference holds. The same camera acts on code and reference.
    yaw = -0.58 * (1 - ease(time, 0, scene.local(3)[0]))
    level = c.straight * (1 - c.swap) + c.sym_straight * c.swap
    elevation = 0.76 + 0.31 * c.arrival + 0.32 * level + 0.045 * np.sin(orbit * TAU)
    pullback = ease(c.comparison, 0, 0.80)
    # Facing +x exposes the full vertical extent of the held-out cloud.
    # Allow room for outliers as well as the labels at full zoom.
    scale = (189 + 14 * c.arrival) * (1 - 0.225 * pullback)
    layers = []
    for name, weight in (("grae", 1 - c.swap), ("surrogate_grae", c.swap)):
        if weight <= 0:
            continue
        stage = Stage(yaw, elevation)
        real = name == "grae"
        pos = stage.at(275 * pullback, 33 - 9 * pullback)
        _code(stage, data, name, pos, scale,
              straight=c.straight if real else c.sym_straight, beads=c.beads,
              errors=c.errors if real else c.sym_errors, marker=c.marker, sweep=c.sweep)
        amount = ease(c.comparison, 0.67, 1)
        if amount:
            # Dissolve the recorded population back in at exactly the same
            # scale as the symmetrized one, even during the transition.
            if amount < 1:
                layers.append((stage, 1 - amount))
                stage = Stage(yaw, elevation)
                _code(stage, data, name, pos, scale, straight=1, beads=1, errors=1)
            _code(stage, data, "grae", stage.at(-279, 24), scale, straight=1, beads=1, errors=1)
            weight = amount
        layers.append((stage, weight))
    return layers


def exposures(scene: SceneTiming, frame: int, data: Mapping) -> Layers:
    """Return the 3-D scenes and dissolve weights for a local frame number."""
    if scene.id == "s9_outlook":
        from video.blender.outlook import outlook
        return outlook(scene, frame, data)
    return {"s1_hook": _hook, "s6_main": _main}[scene.id](scene, frame, data)
