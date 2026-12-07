"""Regression tests for the exploratory, post hoc asymmetric-Poisson control."""

import argparse
from importlib import import_module

import numpy as np
import pytest

from tgml.config import project_root


@pytest.fixture
def x1(monkeypatch):
    monkeypatch.syspath_prepend(str(project_root()))
    return import_module("experiments.x1_poisson_tuning_control")


def test_surrogate_draws_from_each_guarded_recorded_curve(x1):
    # Training bin 0 has two observations, bin 1 is empty. The last two
    # windows test circular interpolation and held-out count exclusion.
    theta = np.deg2rad([45, 45, 225, 315, 135, 0])
    counts = np.array([[2, 17], [6, 1], [8, 1], [2, 5], [100, 80], [90, 110]])
    train = np.arange(4)
    expected_rates = np.array([[4, 9], [4, 9], [8, 1], [2, 5], [6, 5], [3, 7]])
    for seed in (9, 25):
        expected = np.random.default_rng(seed).poisson(expected_rates)
        observed = x1._surrogate_counts(counts, theta, train, seed, n_bins=4)
        np.testing.assert_array_equal(observed, expected)


def test_label_free_fits_use_only_surrogate_inputs(x1, tmp_path, monkeypatch):
    common = x1.common
    ctx = common.setup(argparse.Namespace(
        smoke=True, config="configs/frozen.yaml", out=tmp_path / "out",
        figdir=tmp_path / "fig", folds=None, n_jobs=1,
    ))
    ctx.cfg["model"]["steps"] = 1
    fold = ctx.folds[0]
    seed = common.seed_for(ctx, 0, 0)
    data = common.prepare(ctx, fold, "natural", seed)
    raw = ctx.session.counts[:, ctx.session.unit_group == "adn"]
    counts = x1._surrogate_counts(raw, ctx.session.theta, fold.train_idx, seed)
    x = np.sqrt(counts.astype(float))
    x -= x[data.train_idx].mean(axis=0)
    actual_reference = common.phate_reference
    actual_train = common.train_model
    references = []
    arms = []

    def reference(inputs, fit_seed, cfg):
        np.testing.assert_allclose(inputs, x[data.train_idx], atol=1e-6)
        assert fit_seed == seed
        y = actual_reference(inputs, fit_seed, cfg)
        references.append(y)
        return y

    def train(inputs, arm, steps, fit_seed, **kwargs):
        np.testing.assert_allclose(inputs, x[data.train_idx], atol=1e-6)
        np.testing.assert_allclose(kwargs["X_val"], x[fold.val_idx], atol=1e-6)
        assert kwargs["theta"] is None and kwargs["labeled"] is None
        assert kwargs["sup_weight"] is None and kwargs["lam_s"] == 0
        assert fit_seed == seed and steps == 1
        if arm == "grae":
            np.testing.assert_array_equal(kwargs["y_ref"], references[0])
        else:
            assert kwargs["y_ref"] is None
        arms.append(arm)
        return actual_train(inputs, arm, steps, fit_seed, **kwargs)

    monkeypatch.setattr(common, "phate_reference", reference)
    monkeypatch.setattr(common, "train_model", train)
    scores = x1._score_control(ctx, data, seed)
    assert set(arms) == set(scores) == {"ae", "grae"}
    assert len(references) == 1


def test_difference_pairs_seed_averaged_window_errors(x1):
    theta = np.tile(np.deg2rad(np.arange(15, 360, 30)), 5)
    t = np.arange(len(theta), dtype=float)
    varying = np.arange(len(t)) % 7
    rows = []
    for model, shift in (("recorded", 8), ("asymmetric_poisson", 3)):
        for seed, sign in enumerate([1, -1]):
            for readout, err in (("rigid", 10 + shift + varying + seed),
                                 ("monotone", 5 + varying)):
                rows.append(dict(model=model, readout=readout, seed=seed, fold=0,
                                 theta=theta, t=t, pred=theta + sign * np.deg2rad(err)))
    a, b, truth, times = x1._metric_difference(rows, "recorded", "asymmetric_poisson")
    np.testing.assert_allclose(a, 13.5)
    np.testing.assert_allclose(b, 8.5)
    np.testing.assert_array_equal(truth, theta)
    np.testing.assert_array_equal(times, t)
    for r in rows:
        if r["model"] == "recorded":
            r["t"] = t + 0.1
    with pytest.raises(ValueError, match="windows"):
        x1._metric_difference(rows, "recorded", "asymmetric_poisson")
