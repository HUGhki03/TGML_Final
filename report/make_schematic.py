"""Draw the autoencoder losses and the held-out readouts in report points."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from tgml.config import load_config


INK = "#182F40"
MUTED = "#475965"
RULE = "#A6B4BC"
BLUE = "#0072B2"
ORANGE = "#D55E00"


def _box(ax: Axes, x: float, y: float, w: float, h: float,
         fill: str = "#F4F6F7", edge: str = RULE) -> None:
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=2.5",
        linewidth=0.8, edgecolor=edge, facecolor=fill,
    ))


def _arrow(ax: Axes, start: tuple, end: tuple, color: str = MUTED) -> None:
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=8, linewidth=1,
        color=color, shrinkA=0, shrinkB=0,
    ))


def _arms(ax: Axes, arms: dict) -> None:
    # Pack inline so the two weight colors remain attached to their symbols.
    def token(label: str, color: str = INK, bold: bool = False) -> TextArea:
        return TextArea(label, textprops={
            "color": color, "size": 10.2 if label.startswith("$") else 8, "weight": "bold" if bold else "normal",
        })

    weights = [token("Loss weights  ("), token(r"$\lambda_g$", BLUE), token(", "),
               token(r"$\lambda_s$", ORANGE), token(")")]
    groups = [HPacker(children=weights, sep=0, pad=0, align="baseline")]
    for key, name in [("ae", "AE"), ("grae", "GRAE"),
                      ("sup", "Supervised AE"), ("hybrid", "Hybrid")]:
        pair = arms[key]
        parts = [token(name, bold=True), token(" ("),
                 token(f"{pair['lam_g']:g}", BLUE), token(", "),
                 token(f"{pair['lam_s']:g}", ORANGE), token(")")]
        groups.append(HPacker(children=parts, sep=0, pad=0, align="baseline"))
    strip = HPacker(children=groups, sep=8, pad=0, align="baseline")
    ax.add_artist(AnnotationBbox(strip, (198, 120), frameon=False, pad=0))


def main() -> None:
    """Export a full-width vector schematic and matching 300 dpi raster."""
    cfg = load_config()
    model = cfg["model"]
    units = cfg["data"]["expected_units"]["adn"]
    layers = [units, *model["hidden"], model["latent"]]
    n = cfg["splits"]["n_train"]
    readouts = cfg["readouts"]
    width, height = 396, 240
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "text.color": INK, "pdf.fonttype": 42,
                         "mathtext.fontset": "dejavusans"})
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(height, 0))
    ax.axis("off")

    def label(x, y, text, **style):
        ax.text(x, y, text, ha="center", va="center", **style)

    # Route reconstruction above the forward path and auxiliary losses below.
    ax.plot([374, 374, 43, 43], [23, 9, 9, 16], color=MUTED, lw=0.7)
    _arrow(ax, (43, 15), (43, 22))
    label(201, 9, r"$\mathrm{MSE}(x,\hat{x})$ · all arms",
          bbox=dict(facecolor="white", edgecolor="none", pad=2))
    stages = [
        (2, 91, [(f"{units} ADn counts $x$", 30), ("sqrt, centered", 40),
                 (f"{n} training windows", 49)]),
        (103, 61, [("Encoder", 35), ("–".join(map(str, layers)), 46)]),
        (176, 56, [(r"Code $z$", 35), (f"{layers[-1]}-D", 46)]),
        (246, 79, [("Decoder", 35), ("–".join(map(str, reversed(layers))), 46)]),
        (340, 53, [("Output", 35), (r"$\hat{x}$", 46)]),
    ]
    for left, w, rows in stages:
        code = left == stages[2][0]
        _box(ax, left, 23, w, 32, "#284657" if code else "#F4F6F7")
        for i, (line, y) in enumerate(rows):
            label(left + w / 2, y, line, weight="normal" if i else "bold",
                  color="white" if code else INK, fontsize=8 if i else 9)
    for (left, w, _), (following, _, _) in zip(stages, stages[1:]):
        _arrow(ax, (left + w, 39), (following, 39))

    _box(ax, 2, 82, 168, 26, "#EFF7FB", BLUE)
    _box(ax, 238, 82, 155, 26, "#FDF4EE", ORANGE)
    label(86, 90, rf"PHATE $y$ on the same {n} windows", weight="bold")
    label(86, 101, rf"Label-free, fixed $t={cfg['phate']['t']}$")
    label(315.5, 90, r"Tracked head angle $\theta$", weight="bold")
    label(315.5, 101, r"Labeled windows $L\subseteq$ training")
    _arrow(ax, (43, 55), (43, 82), BLUE)
    _arrow(ax, (159, 82), (189, 55), BLUE)
    _arrow(ax, (239, 82), (218, 55), ORANGE)
    label(113, 69, r"$\lambda_g\cdot\mathrm{MSE}(z,y)$", color=BLUE, fontsize=10.2)
    label(316, 69, r"$\lambda_s\cdot\langle 1-\cos(\theta-s\,\arg z-\varphi)\rangle_L$",
          color=ORANGE, fontsize=10.2)
    _arms(ax, model["arms"])

    ax.hlines(132, 2, 393, color=RULE, lw=0.7)
    ax.text(2, 145, "Readouts of the frozen code", fontsize=10, weight="bold")
    ax.text(393, 145, "Evaluated on the held-out block", ha="right", color=MUTED)
    ladder = [
        (2, "R0  Rigid", "Rotate or reflect the", "arc-length coordinate", "metric"),
        (135, "R1  Monotone", "Add a monotone circle map",
         f"with {readouts['monotone_knots']} knots", "topology"),
        (268, "R2  kNN", "$k$ nearest labeled training",
         rf"codes ($k\leq {readouts['knn_max_k']}$)", "information"),
    ]
    for left, title, first, second, level in ladder:
        center = left + 62.5
        _box(ax, left, 152, 125, 49)
        label(center, 160, title, fontsize=9, weight="bold")
        label(center, 172, first)
        label(center, 181, second)
        label(center, 194, f"Pass ⇒ {level}", weight="bold")

    # Paired brackets span neighboring readouts. The final gap compares arms.
    for left, right, gap in [
        (65, 155, r"$G_M=\mathrm{R0}-\mathrm{R1}$"),
        (178, 272, r"$G_O=\mathrm{R1}-\mathrm{R2}$"),
    ]:
        ax.plot([left, left, right, right], [202, 206, 206, 202], lw=.7, color=MUTED)
        label((left + right) / 2, 215, gap, fontsize=10.2)
    ax.text(2, 216, "Within GRAE", color=MUTED, fontsize=8)
    label(329, 215, r"$G_I=\mathrm{GRAE(R2)}-\mathrm{Sup(R2)}$", fontsize=10.2)
    ax.text(2, 235, "Affine ridge is a side reference. Supervised arms also use their angle head.",
            color=MUTED, fontsize=8)

    output = Path(__file__).resolve().parents[1] / "figures"
    output.mkdir(exist_ok=True)
    fig.savefig(output / "fig1_schematic.pdf", metadata={"CreationDate": None})
    fig.savefig(output / "fig1_schematic.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
