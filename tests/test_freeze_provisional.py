"""Selection rules and training boundaries for the B9 calibration."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from tgml.config import project_root


@pytest.fixture
def calibration(monkeypatch):
    monkeypatch.syspath_prepend(str(project_root()))
    from scripts import freeze_provisional

    return freeze_provisional


def test_diffusion_time_uses_half_up_median(calibration):
    assert calibration._summarize_times([11, 7, 6, 4]) == {
        "per_seed": [11, 7, 6, 4], "median": 6.5, "frozen": 7,
    }


@pytest.mark.parametrize("last, expected, at_bound", [(2, 100, False), (0, 150, True)])
def test_steps_use_first_minimum_of_seed_mean(calibration, last, expected, at_bound):
    curves = [[(50, 1), (100, 3), (150, last)], [(50, 7), (100, 1), (150, 2)]]
    summary = calibration._summarize_steps(curves)
    assert summary["frozen"] == expected
    assert summary["hit_upper_bound"] is at_bound
    assert summary["checkpoints"] == [50, 100, 150]
    assert summary["mean_curve"] == [4, 2, (last + 2) / 2]
    assert summary["min_mse"] == min(summary["mean_curve"])


def test_ae_receives_only_train_and_validation_features(calibration):
    train = np.zeros((10, 3))
    val = np.ones((4, 3))
    params = {"steps": 50, "lr": 0.001, "r_min": 0.05}
    with patch.object(calibration, "train_model", wraps=calibration.train_model) as fit:
        curve = calibration._ae_curve(train, val, params, 7)
    fit.assert_called_once_with(
        train, name="ae", steps=50, seed=7, lr=0.001, r_min=0.05,
        lam_g=0.0, lam_s=0.0, theta=None, labeled=None, y_ref=None,
        X_val=val, eval_every=50,
    )
    assert len(curve) == 1 and curve[0][0] == 50 and np.isfinite(curve[0][1])


def test_floor_uses_sqrt_training_counts_and_session_columns(calibration):
    session = SimpleNamespace(
        counts=np.array([[9, 7, 0], [10, 7, 4], [1, 7, 9]]),
        unit_group=np.array(["adn", "other", "adn"]),
    )
    cfg = {"seeds": {"base": 10}, "preprocess": {"zscore_var_floor": 0.01},
           "phate": {}, "model": {}, "calibration": {"max_steps": 50}}
    ctx = SimpleNamespace(cfg=cfg, session=session, folds=[0, 1], seeds=[0])
    draws = [
        SimpleNamespace(train_idx=np.array([0, 2]), X_train=None),
        SimpleNamespace(train_idx=np.array([0, 1]), X_train=None, X_val=None),
    ]
    with (patch.object(calibration.common, "prepare", side_effect=draws),
          patch.object(calibration, "_optimal_time", return_value=3),
          patch.object(calibration, "_ae_curve", return_value=[(50, 1.0)])):
        result = calibration._calibrate(ctx)
    floor = result["zscore_floor"]
    assert floor["min_var"] == pytest.approx((10**0.5 - 3)**2 / 4)
    assert (floor["n_pairs"], floor["n_below_floor"]) == (4, 1)
    assert floor["where"] == {"unit_column": 0, "fold": 1, "seed_index": 0, "seed": 1010}


@pytest.mark.parametrize("smoke, parent", [(False, Path()), (True, Path("smoke"))])
def test_calibration_default_paths(calibration, monkeypatch, smoke, parent):
    monkeypatch.setattr(sys, "argv", ["freeze"] + (["--smoke"] if smoke else []))
    args = calibration._parse_args()
    assert args.out == Path("results") / parent / "calibration"
    assert args.figdir == Path("figures") / parent / "calibration"


def test_smoke_rejects_full_calibration_destination(calibration, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["freeze", "--smoke", "--out", "results/calibration"])
    with pytest.raises(ValueError, match="calibration"):
        calibration._parse_args()
