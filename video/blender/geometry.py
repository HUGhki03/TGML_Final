"""Small vectorised mesh builder for the orthographic Cycles stage.

World units correspond to pixels at the storyboard's 1080p reference size.
The camera orbits in 3-D. Only layout offsets and marker reticles are in its
image plane. Colour inputs here are sRGB, like video.style.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from video import style
from video.blender.motion import TAU, unit_xy

BG = np.array(style.hex_to_rgb(style.BACKGROUND))
WHITE = np.array(style.hex_to_rgb(style.TEXT))
GOLD = np.array(style.hex_to_rgb(style.ACCENT))
Z = np.array([0.0, 0.0, 1.0])
X0, Y0, X1, Y1 = style.STAGE_3D
WIDTH, HEIGHT = X1 - X0, Y1 - Y0


def xyz(xy: np.ndarray, z: float | np.ndarray = 0) -> np.ndarray:
    """Lift (..., 2) positions onto the plane of the given height."""
    xy = np.asarray(xy)
    return np.concatenate([xy, np.broadcast_to(z, xy.shape[:-1])[..., None]], axis=-1)


def mix(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Linear interpolation of coordinates or sRGB colours."""
    return (1 - t) * a + t * b


def linear(rgb: np.ndarray) -> np.ndarray:
    """Convert (..., 3) sRGB to the linear light used by Cycles emission."""
    rgb = np.maximum(rgb, 0.0)
    return np.where(rgb < 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _normalise(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


@lru_cache(maxsize=128)
def _triangles(rows, cols, closed):
    # Two triangles per face of a wraparound strip. A tube can have a
    # periodic path, while a disk profile has two distinct endpoints.
    i = np.arange(rows * cols, dtype=np.int32).reshape(rows, cols)
    j = np.roll(i, -1, axis=1)
    k, l = np.roll(i, -1, axis=0), np.roll(j, -1, axis=0)
    faces = np.stack((i, j, k, k, j, l), axis=-1)
    return (faces if closed else faces[:-1]).reshape(-1, 3)


@dataclass
class Stage:
    """Geometry for a single exposure. Azimuth and elevation are radians."""

    yaw: float
    elevation: float
    meshes: list = field(default_factory=list)
    particles: dict = field(default_factory=lambda: {"matte": [], "pearl": []})
    anchors: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        h, v = np.cos(self.elevation), np.sin(self.elevation)
        self.right = np.array([c, s, 0.0])
        self.up = np.array([-s * v, c * v, h])
        self.eye = np.cross(self.right, self.up)
        self.basis = np.array([self.right, self.up, self.eye])
        self.light = _normalise(-0.5 * self.right + 0.9 * self.up + self.eye)

    def at(self, x: float = 0, y: float = 0, depth: float = 0) -> np.ndarray:
        """Locate a 3-D origin relative to stage centre, with y increasing up."""
        return x * self.right + y * self.up + depth * self.eye

    def project(self, points: np.ndarray) -> np.ndarray:
        """Project (..., 3) world points to (..., 2) full-frame 1080p pixels."""
        # Studio uses this same orthographic basis, scale and crop. Translation
        # along the eye ray has no effect on the image-plane coordinates.
        xy = np.asarray(points) @ self.basis[:2].T
        return xy * (1, -1) + (X0 + WIDTH / 2, Y0 + HEIGHT / 2)

    def balls(self, pos: np.ndarray, radius: np.ndarray | float,
              color: np.ndarray, pearl: bool = False) -> None:
        """Add analytical Cycles spheres at (n, 3) world coordinates."""
        p = np.asarray(pos).reshape(-1, 3)
        r = np.broadcast_to(radius, (len(p),))
        rgb = np.broadcast_to(color, p.shape)
        self.particles["pearl" if pearl else "matte"].append((p, r, rgb))

    def surface(self, pos: np.ndarray, rgb: np.ndarray, closed: bool = False) -> None:
        """Join successive closed cross sections (..., rows, sides, 3)."""
        rows, cols = pos.shape[-3:-1]
        copies = pos.size // (3 * rows * cols)
        tri = _triangles(rows, cols, closed)
        if copies > 1:
            offsets = np.arange(copies, dtype=np.int32)[:, None, None] * rows * cols
            tri = (tri + offsets).reshape(-1, 3)
        self.meshes.append((pos.reshape(-1, 3), np.broadcast_to(rgb, pos.shape).reshape(-1, 3),
                            tri))

    def tube(self, path: np.ndarray, radius: np.ndarray | float, color: np.ndarray,
             *, closed: bool = False, sides: int = 10, axis: np.ndarray = Z,
             relief: float = 0.3) -> None:
        """Sweep a circular section along an (n, 3) polyline without smoothing it."""
        p = np.asarray(path)
        tangent = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
        if not closed:
            tangent[0], tangent[-1] = p[1] - p[0], p[-1] - p[-2]
        tangent = _normalise(tangent)
        radial = _normalise(np.cross(tangent, axis))
        normal = np.cross(radial, tangent)
        c, s = unit_xy(TAU * np.arange(sides) / sides).T
        normals = radial[:, None, :] * c[:, None] + normal[:, None, :] * s[:, None]
        verts = p[:, None, :] + np.asarray(radius)[..., None, None] * normals
        # An emissive tube still needs form lighting to read as a solid.
        # Bake a broad key and narrow glint instead of adding noisy indirect light.
        key = np.clip(normals @ self.light, 0, 1)
        glint = np.maximum(0, normals @ _normalise(self.light + self.eye)) ** 18
        rgb = np.broadcast_to(color, p.shape)[:, None, :]
        rgb = rgb * (1 - relief + relief * key[..., None]) + 0.46 * relief * glint[..., None]
        self.surface(verts, rgb, closed)

    def ring(self, center: np.ndarray, size: float, width: float, color: np.ndarray,
             *, face_camera: bool = False, steps: int = 192, relief: float = 0.15) -> None:
        """Draw a reference circle in the ground or camera plane."""
        unit = xyz(unit_xy(np.arange(steps) * TAU / steps))
        pos = center + size * (unit @ self.basis if face_camera else unit)
        self.tube(pos, width, color, closed=True, sides=8,
                  axis=self.eye if face_camera else Z, relief=relief)

    def segments(self, a: np.ndarray, b: np.ndarray, width: np.ndarray | float,
                 color: np.ndarray, *, sides: int = 8, relief: float = 0) -> None:
        """Build a batch of capped cylinders between paired (n, 3) endpoints."""
        a, b = np.atleast_2d(a, b)
        d = _normalise(b - a)
        helper = np.where((np.abs(d[:, 2]) > 0.95)[:, None], [1, 0, 0], Z)
        u = _normalise(np.cross(d, helper))
        v = np.cross(d, u)
        c, s = unit_xy(TAU * np.arange(sides) / sides).T
        normal = u[:, None, :] * c[:, None] + v[:, None, :] * s[:, None]
        side = normal * np.asarray(width)[..., None, None]
        a, b = a[:, None, :], b[:, None, :]
        pos = np.stack([a + 0 * side, a + side, b + side, b + 0 * side], axis=1)
        key = np.maximum(0, normal @ self.light)
        rgb = np.broadcast_to(color, (len(pos), 3))[:, None, :]
        wall = rgb * (1 - relief + relief * key[..., None])
        self.surface(pos, np.stack([wall, wall, wall, wall], axis=1))

    def disc(self, center: np.ndarray, radius: float, fade: float = 1) -> None:
        """Turn a low-profile, chamfered graphite arena with a shaded lip."""
        profile = np.array([
            [0.0, -0.067], [0.97, -0.067], [0.999, -0.046], [1.0, -0.014],
            [0.985, 0.0], [0.925, 0.0], [0.912, -0.012], [0.897, -0.014],
            [0.88, -0.005], [0.35, -0.005], [0.0, -0.005],
        ])
        colors = np.array([
            [0.05, 0.07, 0.11], [0.05, 0.07, 0.11], [0.13, 0.18, 0.25],
            [0.16, 0.22, 0.30], [0.34, 0.43, 0.56], [0.14, 0.19, 0.26],
            [0.06, 0.08, 0.12], [0.07, 0.09, 0.13], [0.105, 0.145, 0.20],
            [0.069, 0.102, 0.15], [0.076, 0.114, 0.17],
        ])
        unit = unit_xy(TAU * np.arange(192) / 192)
        pos = xyz(profile[:, 0, None, None] * unit, profile[:, 1, None])
        key = (xyz(unit) @ self.light)[None, :, None]
        rgb = colors[:, None, :] * (1 + 0.38 * key)
        self.surface(center + radius * pos, mix(BG, rgb, fade))

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Exact projected bounds of all vertices and point spheres, stage units."""
        v = np.concatenate([p for p, _, _ in self.meshes]) if self.meshes else np.zeros((1, 3))
        q = v @ self.basis[:2].T
        lo, hi = q.min(axis=0), q.max(axis=0)
        for group in self.particles.values():
            for p, radius, _ in group:
                q = p @ self.basis[:2].T
                lo = np.minimum(lo, (q - radius[:, None]).min(axis=0))
                hi = np.maximum(hi, (q + radius[:, None]).max(axis=0))
        return lo, hi
