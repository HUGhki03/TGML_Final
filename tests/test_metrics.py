"""Circular error and equal weighting of occupied true-angle sectors."""

import numpy as np
import pytest


def test_metrics():
    from tgml.metrics import circ_err_deg, sector_balanced_mae

    assert circ_err_deg(np.deg2rad(350), np.deg2rad(10)) == pytest.approx(20)
    np.testing.assert_allclose(circ_err_deg([np.pi, 6 * np.pi], [0, 0]), [180, 0])
    rng = np.random.default_rng(4840)
    pred, true = rng.uniform(0, 2 * np.pi, size=(2, 12_000))
    assert sector_balanced_mae(pred, true) == pytest.approx(90, abs=3)


def test_errors_grouped_by_true_sector_and_empty_sectors_skipped():
    from tgml.metrics import per_sector_mae, sector_balanced_mae

    true = np.deg2rad([10, 10, 10, 100])
    pred = np.deg2rad([10, 20, 30, 160])
    np.testing.assert_allclose(
        per_sector_mae(pred, true, 4), [10, 60, np.nan, np.nan]
    )
    assert sector_balanced_mae(pred, true, 4) == pytest.approx(35)
