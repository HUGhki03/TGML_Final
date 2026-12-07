"""Checks on the z-scored H4 inputs, label boundary, and paired benefit."""

import argparse
from importlib import import_module

import numpy as np
import pytest

from tgml.config import project_root
from tgml.data import preprocess


@pytest.fixture
def diag(monkeypatch):
    monkeypatch.syspath_prepend(str(project_root()))
    return import_module("experiments.h4_untuned_zscore")


@pytest.fixture
def ctx(diag, tmp_path):
    return diag.common.setup(argparse.Namespace(
        smoke=True, config="configs/frozen.yaml", folds=[1], n_jobs=1,
        out=tmp_path / "results", figdir=tmp_path / "figures",
    ))


def test_fold_one_s1_inputs_other_unit_order_and_label_boundary(diag, ctx, monkeypatch):
    from experiments.s1_sensitivity import _conditions

    ctx.cfg["model"]["steps"] = 1
    s1, _ = _conditions(ctx)["zscore"]
    seed = diag.common.seed_for(ctx, 1, 0)
    base = diag.common.prepare(s1, ctx.folds[1], "natural", seed)
    counts = ctx.session.counts
    groups = ctx.session.unit_group
    combined = np.column_stack((counts[:, groups == "adn"], counts[:, groups == "other"]))
    both = preprocess(combined, base.train_idx, "zscore", s1.cfg["preprocess"]["zscore_var_floor"])
    n_adn = base.X_train.shape[1]
    by_width = {n_adn: (base.X_train, base.X_val, base.X_test),
                combined.shape[1]: (both[base.train_idx], both[base.val_idx], both[base.test_idx])}

    reference_calls, fit_calls, test_calls = [], [], []
    original_reference = diag.common.phate_reference
    original_train = diag.common.train_model
    original_encode = diag.encode

    def reference(x, seed_arg, cfg):
        # This exact signature catches any labels passed to the PHATE fitter.
        assert seed_arg == seed and cfg["preprocess"]["mode"] == "zscore"
        reference_calls.append(x.shape[1])
        np.testing.assert_array_equal(x, by_width[x.shape[1]][0])
        return original_reference(x, seed_arg, cfg)

    def train(x, name, steps, seed_arg, **kwargs):
        assert steps == 1 and seed_arg == seed
        fit_calls.append((x.shape[1], name))
        np.testing.assert_array_equal(x, by_width[x.shape[1]][0])
        np.testing.assert_array_equal(kwargs["X_val"], by_width[x.shape[1]][1])
        if name == "grae":
            assert kwargs["theta"] is kwargs["labeled"] is None
        else:
            assert name == "hybrid" and kwargs["labeled"].all()
            np.testing.assert_array_equal(kwargs["theta"], base.theta_train)
        return original_train(x, name, steps, seed_arg, **kwargs)

    def encode(fitted, x):
        if len(x) == len(base.test_idx):
            np.testing.assert_array_equal(x, by_width[x.shape[1]][2])
            test_calls.append(x.shape[1])
        return original_encode(fitted, x)

    monkeypatch.setattr(diag.common, "phate_reference", reference)
    monkeypatch.setattr(diag.common, "train_model", train)
    monkeypatch.setattr(diag, "encode", encode)
    stores, variance = diag._collect(diag._zscore_context(ctx))
    assert ctx.cfg["preprocess"]["mode"] == "sqrt_center"
    assert reference_calls == [31, 49] and sorted(test_calls) == [31, 31, 49, 49]
    assert fit_calls == [(n, arm) for n in (31, 49) for arm in ("grae", "hybrid")]
    assert all(len(records) == 2 for records in stores.values())
    for key, x in (("session_share", both), ("train_share", both[base.train_idx])):
        var = x.var(axis=0)
        assert variance[0][key] == pytest.approx(var[n_adn:].sum() / var.sum())


def test_delta_preserves_common_fluctuations_and_seed_pairing(diag, ctx):
    # Every paired window has the same increment, despite variable B at both doses.
    stores = {"baseline": [], "untuned": []}
    theta = np.tile(np.deg2rad(np.arange(15, 360, 30)), 30)
    for fold in (0, 1):
        t = (np.arange(len(theta)) + fold * len(theta)) * 0.2
        for rank, sign in enumerate((1, -1)):
            seed = diag.common.seed_for(ctx, fold, rank)
            base_error = 10 + 2 * fold + rank + (np.arange(len(t)) // 100)
            for dose, extra in (("baseline", 0), ("untuned", 3)):
                for arm, err in (("grae", base_error + extra), ("hybrid", 2)):
                    stores[dose].append(dict(model=arm, readout="knn", fold=fold, seed=seed,
                                             t=t, theta=theta, pred=theta + sign * np.deg2rad(err)))
    result = diag._summarize(ctx, stores)
    delta = result["delta"]
    for key in ("diff", "lo", "hi"):
        assert delta[key] == pytest.approx(3.0)
    for key in ("by_fold", "by_seed"):
        np.testing.assert_allclose(list(delta["spread"][key].values()), [3.0, 3.0])
    assert result["baseline"]["lo"] < result["baseline"]["hi"]
    assert result["untuned"]["diff"] - result["baseline"]["diff"] == pytest.approx(3.0)
