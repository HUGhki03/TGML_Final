"""Shared look of the video: frame geometry, colours and the head-direction map.

Imported by the 2-D scenes and by the Blender scenes, so both draw the same
colours in the same places. NumPy only.

Frame layout at 1920 x 1080 (pixels, origin top-left):

* y 0-10        section progress bar (five rubric parts)
* y 10-120      heading band (scene heading, left-aligned at x = 80)
* y 130-930     stage
* y 940-1080    caption band (one caption, centred, at most two lines)

In the three 3-D scenes the Blender frame is the full 1920 x 1080 background.
Its subject stays inside STAGE_3D; the column TEXT_COLUMN is left dark for the
2-D overlay (on-screen text and charts).
"""
from __future__ import annotations

import numpy as np

WIDTH, HEIGHT = 1920, 1080
STAGE = (80, 130, 1840, 930)          # x0, y0, x1, y1
STAGE_3D = (80, 130, 1240, 930)       # subject area of a Blender frame
TEXT_COLUMN = (1290, 150, 1850, 910)  # kept dark by Blender, drawn by the overlay
CAPTION_BAND = (0, 940, 1920, 1080)

BACKGROUND = "#0B0F17"
PANEL = "#141B27"         # cards and chart backgrounds
LIGHT_CARD = "#F4F1EA"    # behind the report schematic
TEXT = "#F2F4F8"
TEXT_DIM = "#9AA4B5"
ACCENT = "#F2C14E"        # highlights, the 5 degree margin line
GOOD = "#4CC38A"          # "closed"
BAD = "#F0617A"           # "open", failed predictions

# Model arms, as in the report figures (Okabe-Ito).
ARM = {"ae": "#9AA4B5", "grae": "#009E73", "sup": "#0072B2", "hybrid": "#D55E00",
       "grae_rigid": "#CC79A7", "bayes": "#C8C8C8"}

SECTIONS = ["problem", "approach", "challenges", "results", "future"]
SECTION_LABEL = {"problem": "Problem", "approach": "Approach", "challenges": "Challenges",
                 "results": "Results", "future": "Outlook"}

# Head direction: a cyclic map of four bright anchors with similar lightness, so
# every direction stays visible on the dark background (the report's "twilight"
# has a near-black quarter). 0 rad = first anchor; colours repeat at 2 pi.
_HD_ANCHORS = np.array([[0.95, 0.66, 0.20],    # amber   0 deg
                        [0.93, 0.33, 0.55],    # rose    90 deg
                        [0.50, 0.46, 0.96],    # violet  180 deg
                        [0.18, 0.74, 0.66]])   # teal    270 deg


def hd_color(theta: np.ndarray | float) -> np.ndarray:
    """RGB in [0, 1] for head direction `theta` (radians), shape (..., 3)."""
    u = np.mod(np.asarray(theta, dtype=float), 2 * np.pi) / (2 * np.pi) * 4
    i = np.floor(u).astype(int) % 4
    w = (u - np.floor(u))[..., None]
    w = w * w * (3 - 2 * w)   # smooth blend between anchors
    return (1 - w) * _HD_ANCHORS[i] + w * _HD_ANCHORS[(i + 1) % 4]


def hex_to_rgb(color: str) -> tuple[float, float, float]:
    return tuple(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5))
