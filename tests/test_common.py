"""Integration checks for the shared head-direction experiment protocol."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess
import sys

from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import pytest
import yaml

from tgml.config import project_root
from tgml.models import angle_head, encode
from tgml.splits import label_mask


@pytest.fixture(scope="module")
def common():
    # The pytest console script adds src/, but experiments lives at the root.
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(project_root()))
        from experiments import common

        yield common


@pytest.fixture(scope="module")
def ctx(common, tmp_path_factory):
    dest = tmp_path_factory.mktemp("common")
    return common.setup(argparse.Namespace(
        smoke=True, config="configs/frozen.yaml", out=dest / "results",
        figdir=dest / "figures", folds=None, n_jobs=1,
    ))


@pytest.fixture(scope="module")
def data(common, ctx):
    return common.prepare(ctx, ctx.folds[0], "natural", common.seed_for(ctx, 0, 0))


@pytest.mark.parametrize("smoke, mode", [(False, "full"), (True, "smoke")])
def test_cli_paths(common, monkeypatch, smoke, mode):
    argv = ["experiment", "--folds", "3", "1"] + (["--smoke"] if smoke else [])
    monkeypatch.setattr(sys, "argv", argv)
    args = common.parse_args("test")
    assert Path(args.out) == Path("results") / mode
    assert Path(args.figdir) == Path("figures") / mode
    assert args.folds == [3, 1] and args.n_jobs == 1


def test_setup_checks_input_and_mode(common, tmp_path):
    cfg = yaml.safe_load((project_root() / "configs/frozen.yaml").read_text())
    cfg["data"]["sha256"] = "0" * 64
    config = tmp_path / "bad.yaml"
    config.write_text(yaml.safe_dump(cfg))
    args = argparse.Namespace(smoke=True, config=config, out=tmp_path / "out",
                              figdir=tmp_path / "fig", folds=None, n_jobs=1)
    with pytest.raises(ValueError, match="(?i)sha-?256"):
        common.setup(args)
    args.config = "configs/frozen.yaml"
    args.out = project_root() / "results/full"
    with pytest.raises(ValueError):
        common.setup(args)
    args.out, args.folds = tmp_path / "out", [4, 2]
    override = common.setup(args)
    assert override.fold_ids == [4, 2] and override.folds[4].k == 4
    assert override.seeds == [0] and common.seed_for(override, 4, 0) == 8840


def test_prepare_shapes(common, ctx, data):
    fold, sess = ctx.folds[0], ctx.session
    assert data.X_train.shape == (720, 31)
    assert data.X_test.shape == (len(fold.test_idx), 31)
    assert np.isin(data.train_idx, fold.train_idx).all()
    np.testing.assert_array_equal(data.test_idx, fold.test_idx)
    np.testing.assert_array_equal(data.val_idx, fold.val_idx)
    raw = np.sqrt(sess.counts[:, sess.unit_group == "adn"])
    center = raw[data.train_idx].mean(axis=0)
    for key in ("train", "val", "test"):
        idx = getattr(data, key + "_idx")
        np.testing.assert_allclose(getattr(data, "X_" + key), raw[idx] - center)
    changed = sess.counts.copy()
    changed[fold.test_idx[0]] += 100
    modified = replace(ctx, session=replace(sess, counts=changed))
    new = common.prepare(modified, fold, "natural", common.seed_for(ctx, 0, 0))
    np.testing.assert_array_equal(data.X_train, new.X_train)
    assert not np.array_equal(data.X_test[0], new.X_test[0])


def test_prepare_unit_selection_and_nuisance(common, ctx, data):
    extra = ctx.session.counts[:, -1:]
    subset = np.array([2, 0])
    added = common.prepare(ctx, ctx.folds[0], "natural", common.seed_for(ctx, 0, 0),
                           units=subset, extra_counts=extra)
    raw = np.sqrt(ctx.session.counts[:, [2, 0, -1]])
    np.testing.assert_allclose(added.X_test, raw[data.test_idx] - raw[data.train_idx].mean(0))
    np.testing.assert_array_equal(added.theta_test, ctx.session.theta[data.test_idx])
    np.testing.assert_array_equal(added.t_test, ctx.session.t[data.test_idx])


def test_fit_and_score_smoke(common, ctx, data):
    seed = common.seed_for(ctx, 0, 0)
    mask = np.ones(len(data.train_idx), bool)
    arms = list(ctx.cfg["model"]["arms"])
    fits = common.fit_arms(ctx, data, arms, mask, seed, steps=50)
    assert set(fits) == set(arms)
    for arm, tr in fits.items():
        train, test = encode(tr, data.X_train), encode(tr, data.X_test)
        scores = common.score_code(ctx, train, test, data.theta_train, mask, trained=tr)
        assert np.isfinite(scores.pop("_radial_cv"))
        names = {"rigid", "monotone", "knn", "affine"}
        if arm in ("sup", "hybrid"):
            names.add("head")
            np.testing.assert_array_equal(scores["head"], angle_head(tr, test))
        assert set(scores) == names
        for pred in scores.values():
            assert pred.shape == data.theta_test.shape and np.isfinite(pred).all()


def test_label_free_pipeline(common, ctx, data):
    seed = common.seed_for(ctx, 0, 0)
    mask = label_mask(len(data.train_idx), 12, seed)
    changed = replace(data, theta_train=np.random.default_rng(seed).permutation(data.theta_train))
    arms = ["grae", "ae"]
    left = common.fit_arms(ctx, data, arms, mask, seed, steps=4)
    right = common.fit_arms(ctx, changed, arms, ~mask, seed, steps=4)
    for arm in arms:
        np.testing.assert_array_equal(encode(left[arm], data.X_test), encode(right[arm], data.X_test))


def test_readouts_use_only_labeled_angles(common, ctx, data):
    mask = label_mask(len(data.train_idx), 12, 734)
    train, test = data.X_train[:, :2], data.X_test[:, :2]
    first = common.score_code(ctx, train, test, data.theta_train, mask)
    hidden = np.where(mask, data.theta_train, np.nan)
    second = common.score_code(ctx, train, test, hidden, mask)
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])


def test_baselines_use_raw_adn_and_shared_grae(common, ctx, data):
    from tgml.decoders import RidgeDecoder

    seed = common.seed_for(ctx, 0, 0)
    mask = label_mask(len(data.train_idx), 48, seed)
    train = np.column_stack((np.arange(len(mask)), np.zeros(len(mask))))
    # One labeled neighbor per query at a small budget. Choose three targets
    # with an exact, observed +60s partner inside the guarded training block.
    bins = np.rint((ctx.session.t - ctx.session.wake_start) / ctx.cfg["data"]["bin_s"]).astype(int)
    valid = ctx.folds[0].train_idx
    shifted = dict(zip(bins[valid], valid, strict=True))
    lag = round(ctx.cfg["nuisance"]["label_shift_s"] / ctx.cfg["data"]["bin_s"])
    block = np.searchsorted(np.linspace(ctx.session.wake_start, ctx.session.wake_stop, 6)[1:-1],
                            ctx.session.t, side="right")
    examples = []
    for i in np.flatnonzero(mask):
        row = data.train_idx[i]
        target = shifted.get(bins[row] + lag)
        if target is not None and block[row] == block[target]:
            examples.append((i, target))
    chosen, targets = np.array(examples[:3]).T
    mask[:] = False
    mask[chosen] = True
    test = train[np.resize(chosen, len(data.test_idx))]
    # Keep this sparse synthetic-label check cheap and independent of PHATE.
    cfg = dict(ctx.cfg, decoders=dict(ctx.cfg["decoders"], tuning_harmonics_max=1))
    base = common.baselines(replace(ctx, cfg=cfg), data, mask, seed,
                            grae_code=(train, test), y_ref=data.X_train[:, :2])
    assert set(base) == {"pca", "phate", "ridge", "bayes", "chance", "shifted"}
    for name in ("pca", "phate"):
        assert set(base[name]) == {"rigid", "monotone", "knn", "affine", "_radial_cv"}
    raw = ctx.session.counts[:, ctx.session.unit_group == "adn"]
    ridge = RidgeDecoder(ctx.cfg["decoders"]["ridge_alpha"])
    expected = ridge.fit(raw[data.train_idx[mask]], data.theta_train[mask]).predict(raw[data.test_idx])
    np.testing.assert_allclose(np.exp(1j * base["ridge"]["direct"]), np.exp(1j * expected))
    np.testing.assert_allclose(np.exp(1j * base["shifted"]["knn"][:3]),
                               np.exp(1j * ctx.session.theta[targets]))
    for results in base.values():
        for name, pred in results.items():
            if name != "_radial_cv":
                assert pred.shape == data.theta_test.shape and np.isfinite(pred).all()


def test_shift_is_clock_based_and_stays_inside_training_blocks(common, ctx, data):
    session = ctx.session
    mask = np.ones(len(data.train_idx), bool)
    # Encode time in the label to recover the chosen source window exactly.
    # Unavailable (held-out and guarded) windows contain unusable sentinel labels.
    eligible = ctx.folds[0].train_idx
    labels = np.full_like(session.t, np.nan)
    labels[eligible] = session.t[eligible]
    clock_ctx = replace(ctx, session=replace(session, theta=labels))
    shifted, delays, wrapped = common._shifted_labels(clock_ctx, data, mask)
    assert np.isfinite(shifted).all()
    lag = ctx.cfg["nuisance"]["label_shift_s"]
    width = ctx.cfg["data"]["bin_s"]
    for block in ctx.folds:
        pool = np.intersect1d(eligible, block.test_idx)
        selected = np.isin(data.train_idx, pool)
        if not selected.any():
            continue
        assert np.isin(shifted[selected], labels[pool]).all()
        times = labels[pool]
        span = times[-1] - times[0] + width
        intended = session.t[data.train_idx[selected]] + lag
        measured = shifted[selected]
        # Restore the positive elapsed time for targets wrapped at block end.
        back = measured < session.t[data.train_idx[selected]]
        np.testing.assert_array_equal(back, wrapped[selected])
        measured = np.where(back, measured + span, measured)
        np.testing.assert_allclose(measured - intended, delays[selected], atol=1e-8)
        assert np.all(delays[selected] >= 0)
    assert np.count_nonzero(delays) == 36
    assert wrapped.sum() == 117


def test_pooled_errors_average_seeds_first(common):
    def row(seed, t, theta, pred):
        return dict(fold=0, seed=seed, model="ae", readout="knn",
                    t=np.array(t), theta=np.deg2rad(theta), pred=np.deg2rad(pred))

    rows = [row(4, [0., 2.], [350, 90], [10, 140]),
            row(5, [2., 0.], [90, 350], [60, 340])]
    # A missing seed must not silently change one side of a paired contrast.
    with pytest.raises(ValueError):
        common.pooled_errors([rows[0], dict(rows[1], model="sup")], "ae", "knn")
    other = [dict(r, fold=1, t=r["t"] + 10) for r in rows]
    err, true, t = common.pooled_errors(other + rows, "ae", "knn")
    np.testing.assert_allclose(err, [15, 40, 15, 40])
    np.testing.assert_allclose(true, np.deg2rad([350, 90, 350, 90]))
    np.testing.assert_array_equal(t, [0., 2., 10., 12.])
    for bad in [rows + [rows[0]], [rows[0], dict(rows[1], t=np.array([2., 1.]))]]:
        with pytest.raises(ValueError):
            common.pooled_errors(bad, "ae", "knn")


def test_output_artifacts(common, ctx, data):
    row = dict(experiment="h2", fold=0, seed=4840, coverage="natural", model="grae",
               readout="knn", n_labels=720, dose=0, theta=np.deg2rad([10, 10, 90]),
               pred=np.deg2rad([20, 20, 120]), recon_mse=0.2, radial_cv=0.1, seconds=1.0)
    df = common.errors_table([row])
    assert df.loc[0, "sb_mae_deg"] == pytest.approx(20)
    common.save_table(ctx, "scores", df, latex_columns=["model", "sb_mae_deg"])
    assert pd.read_csv(ctx.out / "scores.csv").loc[0, "sb_mae_deg"] == pytest.approx(20)
    tex = (ctx.out / "scores.tex").read_text()
    assert "grae" in tex and "natural" not in tex
    path = common.save_predictions(ctx, "angles", theta=data.theta_test, t=data.t_test)
    with np.load(path, allow_pickle=False) as loaded:
        np.testing.assert_array_equal(loaded["theta"], data.theta_test)
    fig = Figure()
    ax = fig.subplots()
    common.plot_codes(ax, data.X_test[:, :2], data.theta_test, "GRAE")
    assert ax.collections[0].get_cmap().name == "twilight" and ax.get_aspect() == 1.0
    common.savefig(fig, ctx, "codes")
    assert (ctx.figdir / "codes.pdf").read_bytes().startswith(b"%PDF")
    assert (ctx.figdir / "codes.png").read_bytes().startswith(b"\x89PNG")
    mask = np.ones(len(data.train_idx), bool)
    fits = common.fit_arms(ctx, data, ["ae"], mask, 4840, steps=1)
    common.save_json(ctx, "summary", {"n_windows": len(data.train_idx)})
    doc = json.loads((ctx.out / "summary.json").read_text())
    meta = doc["provenance"]
    assert Path(meta["config_path"]).name == "frozen.yaml" and meta["smoke"] is True
    assert meta["seeds"]["0"] == [4840] and "torch" in meta["versions"]
    assert meta["fits"][-1]["seconds"] == fits["ae"].seconds


def test_runner_stops_on_first_failure(tmp_path):
    runner = tmp_path / "run_all.sh"
    shutil.copy2(project_root() / runner.name, runner)
    bin_dir = tmp_path / ".venv/bin"
    bin_dir.mkdir(parents=True)
    tests = bin_dir / "pytest"
    tests.write_text("#!/bin/sh\nexit 0\n")
    tests.chmod(0o755)
    (bin_dir / "python").symlink_to(sys.executable)
    scripts = tmp_path / "experiments"
    scripts.mkdir()
    (scripts / "__init__.py").touch()
    (scripts / "common.py").touch()
    (scripts / "h1_audit.py").write_text(
        "import os, sys\nfrom pathlib import Path\n"
        "import common\nfrom experiments import common as package_common\n"
        "assert sys.argv[1:] == ['--smoke']\n"
        "assert str(Path.cwd() / 'src') in os.environ['PYTHONPATH'].split(os.pathsep)\n"
        "for key in ('MPLCONFIGDIR', 'XDG_CACHE_HOME', 'NUMBA_CACHE_DIR'):\n"
        "    assert Path(os.environ[key]).is_relative_to(Path.cwd() / '.cache')\n"
        "sys.exit(17)\n"
    )
    (scripts / "h2_models_by_readouts.py").write_text("raise RuntimeError('ran H2')\n")
    result = subprocess.run([runner, "--smoke"], cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == 17 and "ran H2" not in result.stderr


def test_full_output_rejects_smoke_tree_case_variants(common, tmp_path):
    base = dict(smoke=False, config="configs/frozen.yaml", folds=[0], n_jobs=1)
    root = project_root()
    (tmp_path / "link").symlink_to(root)
    cases = [(root / "results/smoke", tmp_path / "fig"),
             (tmp_path / "link/results/smoke", tmp_path / "fig")]
    # Case variants of an existing directory alias it only on a
    # case-insensitive volume (the macOS default).
    if (root / "RESULTS").exists():
        cases += [(root / "results/SMOKE", tmp_path / "fig"),
                  (tmp_path / "out", root / "figures/Smoke/sub")]
    firmlink = Path("/System/Volumes/Data") / root.relative_to("/")
    if firmlink.exists():
        cases.append((firmlink / "results/smoke", firmlink / "figures/smoke"))
    smoke = root / "results/smoke"
    smoke.mkdir(parents=True, exist_ok=True)
    stat = smoke.stat()
    by_inode = Path(f"/.vol/{stat.st_dev}/{stat.st_ino}")
    if by_inode.exists():
        cases.append((by_inode, tmp_path / "fig"))
    for out, fig in cases:
        with pytest.raises(ValueError, match="smoke tree"):
            common.setup(argparse.Namespace(out=out, figdir=fig, **base))


def test_setup_rejects_architecture_the_trainer_ignores(common, tmp_path):
    cfg = yaml.safe_load((project_root() / "configs/frozen.yaml").read_text())
    cfg["model"]["hidden"] = [13, 7]
    config = tmp_path / "arch.yaml"
    config.write_text(yaml.safe_dump(cfg))
    args = argparse.Namespace(smoke=True, config=config, out=tmp_path / "out",
                              figdir=tmp_path / "fig", folds=[0], n_jobs=1)
    with pytest.raises(ValueError, match="model.hidden"):
        common.setup(args)


def test_paired_pooled_rejects_unmatched_windows(common):
    def row(model, t):
        t = np.asarray(t, float)
        return dict(fold=0, seed=0, model=model, readout="knn", t=t,
                    theta=np.zeros_like(t), pred=np.full_like(t, 0.1))
    store = [row("a", [0.0, 20.0]), row("b", [0.0, 40.0])]
    with pytest.raises(ValueError, match="same test windows"):
        common.paired_pooled(store, ("a", "knn"), ("b", "knn"))
    store = [row("a", [0.0, 20.0]), row("b", [0.0, 20.0])]
    err_a, err_b, theta, t = common.paired_pooled(store, ("a", "knn"), ("b", "knn"))
    assert err_a.shape == err_b.shape == theta.shape == t.shape == (2,)


def test_paired_pooled_rejects_fold_swap(common):
    def row(model, fold, t):
        t = np.asarray(t, float)
        return dict(fold=fold, seed=0, model=model, readout="knn", t=t,
                    theta=np.zeros_like(t), pred=np.full_like(t, 0.1))
    # Same pooled windows, but model b's folds hold each other's windows.
    store = [row("a", 0, [0.0, 20.0]), row("a", 1, [40.0, 60.0]),
             row("b", 0, [40.0, 60.0]), row("b", 1, [0.0, 20.0])]
    with pytest.raises(ValueError, match="in each fold"):
        common.paired_pooled(store, ("a", "knn"), ("b", "knn"))


def test_setup_rejects_alias_of_relocated_smoke_tree(common, tmp_path, monkeypatch):
    # results/smoke may be a symlink to other storage; its target is reserved too.
    project = tmp_path / "project"
    for sub in ("results", "figures", "configs", "data/raw"):
        (project / sub).mkdir(parents=True)
    external = tmp_path / "external"
    external.mkdir()
    (project / "results/smoke").symlink_to(external)
    (project / "figures/smoke").mkdir()
    assert common._enters_reserved(external / "sub", project, "smoke")
    if (project / "RESULTS").exists():  # case-insensitive volume
        assert common._enters_reserved(project / "Results/SMOKE", project, "smoke")
    assert not common._enters_reserved(project / "results/full", project, "smoke")


def test_setup_rejects_relocated_parent_before_mode_dir_exists(common, tmp_path):
    project, external = tmp_path / "project", tmp_path / "external"
    project.mkdir()
    external.mkdir()
    (project / "results").symlink_to(external)
    (project / "figures").mkdir()
    # Neither smoke directory exists yet; both spellings must still be refused.
    assert common._enters_reserved(external / "smoke", project, "smoke")
    assert common._enters_reserved(external / "SMOKE/x", project, "smoke")
    assert common._enters_reserved(project / "figures/Smoke", project, "smoke")
    assert not common._enters_reserved(external / "full", project, "smoke")
    assert not common._enters_reserved(external / "smokey", project, "smoke")


def test_contrast_spread_flags_folds_on_both_sides_of_margin(common):
    rng = np.random.default_rng(0)
    store = []
    for fold, effect in ((0, 2.5), (1, 9.5)):
        t = fold * 1000.0 + np.arange(240) * 0.2
        theta = rng.uniform(0, 2 * np.pi, len(t))
        for s in range(2):
            seed = 4840 + 1000 * fold + s
            for model, err in (("a", effect + 10.0), ("b", 10.0)):
                store.append(dict(fold=fold, seed=seed, model=model, readout="knn", t=t,
                                  theta=theta, pred=theta + np.deg2rad(err)))
    out = common.contrast_spread(store, ("a", "knn"), ("b", "knn"))
    assert out["by_fold"] == pytest.approx({0: 2.5, 1: 9.5})
    # Pooling re-weights sectors, so a seed is near, not at, the fold mean.
    assert out["by_seed"] == pytest.approx({0: 6.0, 1: 6.0}, abs=0.1)
    assert out["unstable"] is True
    assert common.contrast_spread(store, ("a", "knn"), ("b", "knn"),
                                  margins=(-5.0,))["unstable"] is False


def test_contrast_spread_counts_float_noise_at_margin_as_touching(common):
    theta = np.linspace(0.1, 6.0, 120)
    t = np.arange(120) * 0.2
    store = []
    for fold, effect in ((0, 5.0 - 4e-15), (1, 7.0)):
        for model, err in (("a", effect + 10.0), ("b", 10.0)):
            store.append(dict(fold=fold, seed=fold, model=model, readout="knn",
                              t=t + 1000.0 * fold, theta=theta, pred=theta + np.deg2rad(err)))
    assert common.contrast_spread(store, ("a", "knn"), ("b", "knn"))["unstable"] is True
