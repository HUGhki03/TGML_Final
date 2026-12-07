"""Regression tests for the registered single-fold sensitivity comparisons."""

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from importlib import import_module

import numpy as np
import pytest

from tgml.config import project_root


@pytest.fixture
def s1(monkeypatch):
    monkeypatch.syspath_prepend(str(project_root()))
    return import_module("experiments.s1_sensitivity")


@pytest.fixture
def ctx(s1, tmp_path):
    return s1.common.setup(argparse.Namespace(
        smoke=True, config="configs/frozen.yaml", out=tmp_path / "out",
        figdir=tmp_path / "fig", folds=None, n_jobs=1,
    ))


def test_each_condition_changes_only_its_registered_factor(s1, ctx):
    original = deepcopy(ctx.cfg)
    conditions = s1._conditions(ctx)
    all_arms = ("ae", "grae", "sup", "hybrid")
    expected_arms = {
        "main": all_arms, "zscore": all_arms,
        "lam_g=0.01": ("grae", "hybrid"), "lam_g=1.0": ("grae", "hybrid"),
        "lam_s=0.01": ("sup", "hybrid"), "lam_s=0.1": ("sup", "hybrid"),
    }
    assert conditions.keys() == expected_arms.keys()
    for name, (variant, arms) in conditions.items():
        expected = deepcopy(original)
        if name == "zscore":
            expected["preprocess"]["mode"] = "zscore"
        elif name != "main":
            parameter, value = name.split("=")
            for arm in expected_arms[name]:
                expected["model"]["arms"][arm][parameter] = float(value)
        assert variant.cfg == expected
        assert tuple(arms) == expected_arms[name]
    assert ctx.cfg == original


def test_training_inputs_references_and_label_boundary(s1, ctx, monkeypatch):
    # Audit the actual call entering each encoder, including its PHATE reference.
    ctx.cfg["model"]["steps"] = 1
    common = s1.common
    k = ctx.cfg["sensitivity"]["fold"]
    seed = common.seed_for(ctx, k, ctx.seeds[0])
    h2 = common.prepare(ctx, ctx.folds[k], "natural", seed)
    zscale = np.sqrt(np.maximum(h2.X_train.var(axis=0), ctx.cfg["preprocess"]["zscore_var_floor"]))
    calls = []
    references = {}
    train_model = common.train_model
    fit_reference = common.fit_reference

    def capture_reference(variant, data, fit_seed):
        mode = variant.cfg["preprocess"]["mode"]
        assert mode not in references
        np.testing.assert_array_equal(data.train_idx, h2.train_idx)
        expected = h2.X_train if mode == "sqrt_center" else h2.X_train / zscale
        np.testing.assert_allclose(data.X_train, expected)
        reference = fit_reference(variant, data, fit_seed)
        references[mode] = reference
        return reference

    def capture_training(x, name, steps, fit_seed, **kwargs):
        assert fit_seed == seed
        if np.array_equal(x, h2.X_train):
            mode = "sqrt_center"
            np.testing.assert_array_equal(kwargs["X_val"], h2.X_val)
        else:
            mode = "zscore"
            np.testing.assert_allclose(x, h2.X_train / zscale)
            np.testing.assert_allclose(kwargs["X_val"], h2.X_val / zscale)
        if name in ("ae", "grae"):
            assert kwargs["theta"] is None and kwargs["labeled"] is None
        else:
            np.testing.assert_array_equal(kwargs["theta"], h2.theta_train)
            assert kwargs["labeled"].all()
        if name in ("grae", "hybrid"):
            np.testing.assert_array_equal(kwargs["y_ref"], references[mode])
        calls.append((mode, name))
        return train_model(x, name, steps, fit_seed, **kwargs)

    monkeypatch.setattr(common, "train_model", capture_training)
    monkeypatch.setattr(common, "fit_reference", capture_reference)
    s1._collect(ctx, s1._conditions(ctx))
    assert Counter(calls) == {
        ("sqrt_center", "ae"): 1, ("sqrt_center", "grae"): 3,
        ("sqrt_center", "sup"): 3, ("sqrt_center", "hybrid"): 5,
        **{("zscore", arm): 1 for arm in ("ae", "grae", "sup", "hybrid")},
    }


def test_paired_scores_and_information_gap_reference(s1, ctx):
    ctx = replace(ctx, seeds=[0, 1])
    # Opposite signed errors across seeds cancel if predictions are averaged
    # before taking circular errors. The paired mean absolute error is 20 deg.
    theta = np.tile(np.deg2rad(np.arange(15, 360, 30)), 40)
    t = np.arange(len(theta)) * 0.2

    def rows(arm, errors):
        return [dict(fold=0, seed=4840 + s, model=arm, readout=readout,
                     pred=theta + np.deg2rad(error), theta=theta, t=t)
                for s, error in enumerate(errors)
                for readout in ("knn", "rigid", "monotone")]

    stores = {
        "main": rows("grae", [10, -30]) + rows("sup", [3, -3]),
        "zscore": rows("grae", [12, -32]) + rows("sup", [11, -11]),
        "lam_g=1.0": rows("grae", [12, -32]),
    }
    scores, gaps = s1._summarize(ctx, stores)
    for row in scores:
        if row["arm"] == "grae":
            expected = 0 if row["condition"] == "main" else 2
            assert row["mae_deg"] == pytest.approx(20 + expected)
            assert row["seed_min_deg"] == pytest.approx(10 + expected)
            assert row["seed_max_deg"] == pytest.approx(30 + expected)
            if expected:
                for field in ("delta_deg", "delta_lo_deg", "delta_hi_deg"):
                    assert row[field] == pytest.approx(expected)
    for condition, expected in (("main", 17), ("zscore", 11), ("lam_g=1.0", 19)):
        assert gaps[condition]["G_I"]["diff"] == pytest.approx(expected)
