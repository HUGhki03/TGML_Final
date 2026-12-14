"""Compare report figure artists to the archived records, including CI endpoints."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

needs_full = pytest.mark.skipif(
    not (ROOT / "results/full/h2_predictions.npz").is_file(),
    reason="Full h2_predictions.npz is git-ignored and written by ./run_all.sh",
)
needs_smoke = pytest.mark.skipif(
    not (ROOT / "results/smoke/h2_predictions.npz").is_file(),
    reason="Smoke h2_predictions.npz is git-ignored and written by ./run_all.sh --smoke",
)


@pytest.fixture
def generator(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "report"))
    assert (ROOT / "report/make_figures.py").exists(), "Report figure generator missing"
    import make_figures
    return make_figures


@pytest.mark.parametrize("run", ["full", "smoke"])
def test_budget_and_titration_artists(generator, run):
    folder = ROOT / "results" / run
    figure = generator.budget_titration(folder)
    budget, dose = figure.axes
    scores = json.loads((folder / "h3_budget.json").read_text())["scores"]
    doses = json.loads((folder / "h4_titration.json").read_text())["doses"]
    labels = {"Supervised AE (head)": ("sup", "head"), "Hybrid (head)": ("hybrid", "head"),
              "GRAE (kNN)": ("grae", "knn"), "GRAE (rigid)": ("grae", "rigid"),
              "Ridge": ("ridge", "direct"), "Bayes": ("bayes", "direct")}
    assert {bar.get_label() for bar in budget.containers} == set(labels)
    for bar in budget.containers:
        rows = sorted((s for s in scores if (s["model"], s["readout"]) == labels[bar.get_label()]),
                      key=lambda s: s["n_labels"])
        check_points(bar, rows, "n_labels", "sb_mae_deg", "lo_deg", "hi_deg", ceiling=30)
    by_operation = {d["operation"]: d for d in doses}
    assert {bar.get_label() for bar in dose.containers} == set(by_operation)
    for bar in dose.containers:
        check_points(bar, [by_operation[bar.get_label()]], "rho", "B_deg", "B_lo_deg", "B_hi_deg")


def check_points(bar, rows, x, y, lo, hi, ceiling=np.inf):
    line, _, (intervals,) = bar.lines
    np.testing.assert_allclose(line.get_xydata(), [[r[x], r[y]] for r in rows])
    np.testing.assert_allclose(intervals.get_segments(),
                               [[[r[x], min(r[lo], ceiling)], [r[x], min(r[hi], ceiling)]]
                                for r in rows])


@pytest.fixture
def full_run(tmp_path, monkeypatch, generator):
    folder = tmp_path / "results" / "full"
    folder.mkdir(parents=True)
    for name in ("h2_table2.json", "h2_predictions.npz", "h3_budget.json", "h4_titration.json"):
        source = ROOT / "results" / "full" / name
        if name.startswith("h2_"):
            (folder / name).symlink_to(source)
        else:
            (folder / name).write_bytes(source.read_bytes())
    monkeypatch.setattr(generator, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["make_figures.py", "--run", "full"])
    return folder


@needs_full
def test_missing_48_label_scores(generator, full_run, tmp_path, capsys):
    path = full_run / "h3_budget.json"
    data = json.loads(path.read_text())
    data["scores"] = [r for r in data["scores"] if r["n_labels"] != 48]
    path.write_text(json.dumps(data))
    with pytest.raises(SystemExit) as error:
        generator.main()
    assert error.value.code == 1
    message = capsys.readouterr().err
    assert path.name in message and "48" in message
    assert not list((tmp_path / "figures").rglob("report_fig*"))


@needs_full
def test_missing_decoy_24(generator, full_run, tmp_path, capsys):
    path = full_run / "h4_titration.json"
    data = json.loads(path.read_text())
    data["doses"] = [r for r in data["doses"] if r["operation"] != "decoy_24"]
    path.write_text(json.dumps(data))
    with pytest.raises(SystemExit) as error:
        generator.main()
    assert error.value.code == 1
    message = capsys.readouterr().err
    assert path.name in message and "decoy_24" in message
    assert not list((tmp_path / "figures").rglob("report_fig*"))


def test_clipped_budget_endpoint(generator, capsys):
    budget, _ = generator.budget_titration(ROOT / "results" / "smoke").axes
    ridge = next(bar for bar in budget.containers if bar.get_label() == "Ridge")
    _, _, (intervals,) = ridge.lines
    np.testing.assert_allclose(intervals.get_segments()[0][-1], [12, 30])
    arrow, = [line for line in budget.lines if line.get_marker() == r"$\uparrow$"]
    np.testing.assert_allclose(arrow.get_xydata(), [[12, 30]])
    assert not arrow.get_clip_on()
    message = capsys.readouterr().out
    assert "Ridge" in message and "12" in message and "30.98" in message


@needs_smoke
def test_codes_use_figure_fold_and_seed(generator):
    folder = ROOT / "results/smoke"
    meta = json.loads((folder / "h2_table2.json").read_text())
    prefix = f"f{meta['figure_fold']}"
    axes = generator.codes(folder).axes
    with np.load(folder / "h2_predictions.npz") as predictions:
        for ax, model in zip(axes[:-1], ("ae", "grae", "sup", "hybrid", "surrogate_grae"), strict=True):
            key = f"{prefix}_s{meta['figure_seed_index']}_natural_{model}_code"
            artist, = ax.collections
            np.testing.assert_array_equal(artist.get_offsets(), predictions[key])
            np.testing.assert_allclose(artist.get_array(), np.mod(predictions[f"{prefix}_theta"], 2*np.pi))


@pytest.mark.parametrize("run", [pytest.param("smoke", marks=needs_smoke),
                                 pytest.param("full", marks=needs_full)])
def test_codes_show_fourier_means_every_30_degrees(generator, run):
    from experiments.h2_models_by_readouts import ARC_HARMONICS
    from tgml.decoders import harmonics

    folder = ROOT / "results" / run
    meta = json.loads((folder / "h2_table2.json").read_text())
    fold = f"f{meta['figure_fold']}"
    models = ("ae", "grae", "sup", "hybrid", "surrogate_grae")
    panels = generator.codes(folder).axes[:-1]
    with np.load(folder / "h2_predictions.npz") as predictions:
        angle = np.mod(predictions[f"{fold}_theta"], 2 * np.pi)
        design = harmonics(angle, ARC_HARMONICS)
        sectors = harmonics(np.deg2rad(np.arange(0, 360, 30)), ARC_HARMONICS)
        for ax, model in zip(panels, models, strict=True):
            z = predictions[f"{fold}_s{meta['figure_seed_index']}_natural_{model}_code"]
            expected = sectors @ np.linalg.lstsq(design, z, rcond=None)[0]
            marks, = ax.lines
            assert marks.get_marker() == "o" and marks.get_linestyle() == "None"
            assert marks.get_markerfacecolor() == "white" and marks.get_markersize() == 3
            assert marks.get_markeredgecolor() == "black" and marks.get_markeredgewidth() == .5
            assert marks.get_zorder() > ax.collections[0].get_zorder()
            np.testing.assert_allclose(marks.get_xydata(), expected, atol=1e-12)


def test_interval_excluding_estimate_draws(generator, tmp_path):
    """A percentile interval above its estimate must still draw (B14f review)."""
    from matplotlib.figure import Figure
    budgets = np.array([12])
    scores = [dict(model=m, readout=r, n_labels=12, sb_mae_deg=28.9, lo_deg=29.88, hi_deg=33.8)
              for (m, r) in generator.SERIES]
    ax = Figure().subplots()
    generator._budget(ax, scores, budgets)
    for line in ax.lines[:1]:
        assert np.allclose(line.get_ydata(), [28.9])
