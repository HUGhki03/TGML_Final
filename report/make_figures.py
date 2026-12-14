"""Draw compact report figures from archived held-out codes and score intervals."""

import argparse
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    # The report Makefile puts only src/ on PYTHONPATH.
    sys.path.insert(0, str(ROOT))

from experiments.h2_models_by_readouts import ARC_HARMONICS
from tgml.config import load_config
from tgml.decoders import harmonics

BUDGET_CEILING_DEG = 30
STYLE = {"font.size": 7, "axes.titlesize": 8, "axes.linewidth": 0.55,
         "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42}
MODELS = {"ae": "AE", "grae": "GRAE", "sup": "Supervised AE", "hybrid": "Hybrid",
          "surrogate_grae": "Surrogate GRAE"}
SERIES = {
    ("sup", "head"): ("Supervised AE (head)", "#0072B2", "o"),
    ("hybrid", "head"): ("Hybrid (head)", "#D55E00", "s"),
    ("grae", "knn"): ("GRAE (kNN)", "#009E73", "^"),
    ("grae", "rigid"): ("GRAE (rigid)", "#CC79A7", "v"),
    ("bayes", "direct"): ("Bayes", "#444444", "P"),
    ("ridge", "direct"): ("Ridge", "#8C6400", "D"),
}


@contextmanager
def _source(path, required):
    try:
        yield
    except FileNotFoundError as exc:
        raise ValueError(f"{path}: missing file (required for {required})") from exc
    except KeyError as exc:
        raise ValueError(f"{path}: missing key {exc}") from exc


@mpl.rc_context(STYLE)
def codes(folder: Path) -> Figure:
    """Draw the five natural-occupancy codes (n, 2) and their head angles in radians."""
    path = folder / "h2_table2.json"
    with _source(path, "figure_fold and figure_seed_index"):
        meta = json.loads(path.read_text())
        fold = f"f{meta['figure_fold']}"
        prefix = f"{fold}_s{meta['figure_seed_index']}_natural"
    fig = Figure(figsize=(5.5, 1.6))
    axes = fig.subplots(1, len(MODELS))
    fig.subplots_adjust(left=.015, right=.985, bottom=.34, top=.86, wspace=.12)
    path = folder / "h2_predictions.npz"
    with _source(path, f"{fold}_theta and {prefix}_*_code"), np.load(path) as arrays:
        angle = np.mod(arrays[f"{fold}_theta"], 2 * np.pi)
        design = harmonics(angle, ARC_HARMONICS)
        sectors = harmonics(np.arange(12) * np.pi / 6, ARC_HARMONICS)
        for ax, (key, title) in zip(axes, MODELS.items(), strict=True):
            z = arrays[f"{prefix}_{key}_code"]
            cloud = ax.scatter(*z.T, c=angle, cmap="twilight", vmin=0, vmax=2*np.pi,
                               s=.8, linewidths=0, rasterized=True)
            coefs = np.linalg.lstsq(design, z, rcond=None)[0]
            ax.plot(*(sectors @ coefs).T, "o", ms=3, mfc="white", mec="black",
                    mew=0.5, zorder=3)
            ax.set(aspect="equal", adjustable="datalim", title=title)
            ax.set_axis_off()
    fig.text(.025, .14, "Code axes\n(arbitrary units)", va="center")
    bar = fig.colorbar(cloud, cax=fig.add_axes((.32, .255, .36, .04)), orientation="horizontal")
    bar.set_ticks(np.linspace(0, 2*np.pi, 5), labels=["0", "90", "180", "270", "360"])
    bar.set_label("Head direction (°)", labelpad=0)
    return fig


def _budget(ax, scores, budgets):
    by_key = {(r["model"], r["readout"], r["n_labels"]): r for r in scores}
    for (model, readout), (label, color, marker) in SERIES.items():
        rows = [by_key[model, readout, n] for n in budgets]
        y = np.array([r["sb_mae_deg"] for r in rows])
        lo = np.array([r["lo_deg"] for r in rows])
        hi = np.array([r["hi_deg"] for r in rows])
        shown_lo = np.minimum(lo, BUDGET_CEILING_DEG)
        shown_hi = np.minimum(hi, BUDGET_CEILING_DEG)
        # A percentile interval need not contain its estimate; the bar is drawn
        # from a center clamped into the shown interval so both errors are >= 0.
        center = np.clip(y, shown_lo, shown_hi)
        errors = [center - shown_lo, shown_hi - center]
        bar = ax.errorbar(budgets, center, yerr=errors, label=label, color=color, marker=marker,
                          markersize=3, lw=.8, capsize=1.7)
        # Clip only the interval. The estimate keeps its original position on the curve.
        bar.lines[0].set_ydata(y)
        for i in np.flatnonzero(hi > BUDGET_CEILING_DEG):
            ax.plot(budgets[i], BUDGET_CEILING_DEG, marker=r"$\uparrow$", color=color,
                    markersize=7, clip_on=False, zorder=3)
            for endpoint, value in (("lower", lo[i]), ("upper", hi[i])):
                if value > BUDGET_CEILING_DEG:
                    print(f"{label}, {budgets[i]} labels: {endpoint} endpoint "
                          f"{value:.2f}° clipped at {BUDGET_CEILING_DEG}°")
    ax.set(xscale="log", ylim=(0, BUDGET_CEILING_DEG), xlabel="Labeled training windows",
           ylabel="Sector-balanced circular MAE (°)")
    ax.set_xticks(budgets, labels=budgets)
    ax.minorticks_off()


def _titration(ax, doses, decoy_k):
    by_name = {r["operation"]: r for r in doses}
    decoys = [by_name[f"decoy_{k}"] for k in decoy_k]
    path = [by_name["baseline"], *decoys]
    ax.plot([r["rho"] for r in path], [r["B_deg"] for r in path], color=".65", lw=.9)
    margin, = by_name["baseline"]["B_spread"]["margins"]
    ax.axhline(margin, color=".45", lw=.8, ls="--")
    styles = {"baseline": ("#444444", "o", -5, -7, "left"),
              "untuned": ("#009E73", "s", 3, -7, "left"),
              "scrambled": ("#D55E00", "D", -3, -9, "right")}
    for row, marker in zip(decoys, ("^", "v", "P")):
        styles[row["operation"]] = ("#0072B2", marker, -4, 5, "right")
    for name, (color, marker, dx, dy, align) in styles.items():
        row = by_name[name]
        x, y = row["rho"], row["B_deg"]
        ax.errorbar(x, y, yerr=[[y-row["B_lo_deg"]], [row["B_hi_deg"]-y]],
                    label=name, color=color, marker=marker, markersize=3.5, lw=1, capsize=2)
        label = "Baseline" if name == "baseline" else f"{name.split('_')[0].title()} {row['k']}"
        ax.annotate(label, (x, y), (dx, dy), textcoords="offset points", ha=align,
                    va="center", color=color)
    ax.margins(x=.07, y=.23)
    ax.set(xlabel="Added / original variance (ρ)", ylabel="Supervised benefit B (°)")


@mpl.rc_context(STYLE)
def budget_titration(folder: Path) -> Figure:
    """Draw pooled circular MAE and supervised benefit with saved intervals in degrees."""
    config = load_config(smoke=folder.name == "smoke")
    fig = Figure(figsize=(5.5, 2.1))
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(left=.093, right=.98, bottom=.32, top=.87, wspace=.39)
    for ax, name, key, draw, schedule, title in (
        (left, "h3_budget.json", "scores", _budget, config["label_budget"]["n_labels"],
         "(a)  Label budget"),
        (right, "h4_titration.json", "doses", _titration, config["nuisance"]["decoy_k"],
         "(b)  Nuisance titration"),
    ):
        path = folder / name
        with _source(path, key):
            draw(ax, json.loads(path.read_text())[key], schedule)
        ax.set_title(title, loc="left")
        ax.spines[["right", "top"]].set_visible(False)
    fig.legend(*left.get_legend_handles_labels(), loc="lower center", ncols=6, frameon=False,
               handlelength=1, handletextpad=.3, columnspacing=.8, borderaxespad=.2)
    return fig


def main() -> None:
    """Render both report figures at print size for the selected run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=("smoke", "full"), required=True)
    run = parser.parse_args().run
    folder = ROOT / "results" / run
    out = ROOT / "figures" / run
    try:
        figures = {"report_fig2_codes": codes(folder),
                   "report_fig3_budget_titration": budget_titration(folder)}
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")
    out.mkdir(parents=True, exist_ok=True)
    for name, fig in figures.items():
        for ext in ("pdf", "png"):
            fig.savefig(out / f"{name}.{ext}", dpi=300)


if __name__ == "__main__":
    main()
