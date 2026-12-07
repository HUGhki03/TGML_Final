"""Checks for sector-balanced inference on paired head-direction errors."""

import numpy as np
import pytest

from tgml import stats


def windows(n):
    """Cycle through sector centers at 5 Hz."""
    return np.deg2rad(15 + 30 * (np.arange(n) % 12)), np.arange(n) * 0.2


def test_identical_errors():
    theta, t = windows(400)
    errors = np.linspace(0, 180, t.size)
    result = stats.paired_block_bootstrap(errors, errors, theta, t, n_boot=100)
    assert result["diff"] == 0
    assert result["lo"] <= 0 <= result["hi"]
    np.testing.assert_array_equal(result["boot"], np.zeros(100))


def test_constant_offset():
    theta, t = windows(500)
    b = np.random.default_rng(31).uniform(0, 90, t.size)
    result = stats.paired_block_bootstrap(b + 10, b, theta, t, n_boot=200)
    assert result["diff"] == pytest.approx(10, abs=1e-9)
    assert result["lo"] > 5
    assert result["p_above_margin"] < 0.01


@pytest.mark.parametrize("bootstrap", [stats.paired_block_bootstrap, stats.two_level_bootstrap])
def test_five_identical_blocks_at_margin(bootstrap):
    # Each block has 180 degrees of error across 12 sectors of three windows.
    # Individual sector means round, but their exact average is 5 degrees.
    block = np.zeros((12, 3))
    block[:, 0] = [7, 4, 7, 21, 20, 18, 18, 8, 31, 7, 33, 6]
    a = np.tile(block.ravel(), 5)
    theta = np.tile(np.repeat(np.deg2rad(15 + 30 * np.arange(12)), 3), 5)
    t = np.repeat(20 * np.arange(5), block.size) + np.tile(0.2 * np.arange(block.size), 5)
    if bootstrap is stats.two_level_bootstrap:
        a = np.tile(a, (3, 1))
    result = bootstrap(a, np.zeros_like(a), theta, t, n_boot=128, seed=42)

    assert result["n_blocks"] == 5
    np.testing.assert_allclose(result["boot"], 5.0, rtol=0, atol=1e-12)
    assert result["p_above_margin"] == result["p_below_margin"] == 1
    assert stats.classify_gap(result["lo"], result["hi"]) == "unresolved"


def test_blocks_respect_time():
    _, t = windows(3000)
    np.testing.assert_array_equal(stats.block_ids(t), np.repeat(np.arange(30), 100))
    # Empty clock intervals are skipped. Input order and boundary ties survive.
    t = np.array([130.5, 10.5, 30.5, 30.49, 130.7])
    np.testing.assert_array_equal(stats.block_ids(t), [2, 0, 1, 0, 2])
    _, t = windows(500)
    np.testing.assert_array_equal(stats.block_ids(t, 0.2), np.arange(500))


def test_autocorrelation_widens_ci():
    theta, t = windows(1800)
    innovations = np.random.default_rng(812).normal(size=t.size)
    delta = innovations.copy()
    for i in range(1, t.size):
        delta[i] += 0.95 * delta[i - 1]
    args = (50 + delta, np.full_like(t, 50), theta, t)
    blocks = stats.paired_block_bootstrap(*args, block_s=20, n_boot=500, seed=1)
    windows_only = stats.paired_block_bootstrap(*args, block_s=0.2, n_boot=500, seed=1)
    assert blocks["hi"] - blocks["lo"] > windows_only["hi"] - windows_only["lo"]


def test_sector_balance():
    # -15 and 345 degrees are in the same sector. Weights act within sectors.
    theta = np.deg2rad([1, 2, 3, -15, 345, 90])
    errors = np.array([10, 10, 40, 80, 100, 30])
    assert stats.sb_mae_from_errors(errors, theta) == pytest.approx((20 + 90 + 30) / 3)
    weights = np.array([0, 0, 3, 1, 3, 0])
    assert stats.sb_mae_from_errors(errors, theta, weights) == (40 + 95) / 2


def test_paired_block_distribution():
    # With two blocks, the only possible resamples are AA, AB/BA and BB.
    theta = np.deg2rad([10, 10, 40, 40])
    t = np.array([0, 1, 2, 20])
    a = np.array([10, 30, 70, 0])
    b = np.array([0, 0, 0, 10])
    # AA has sector means 20 and 70. AB has means 20 and 30. BB has only -10.
    result = stats.paired_block_bootstrap(
        a, b, theta, t, n_boot=1000, seed=15, ci=0.6, margin=25
    )
    boot = result["boot"]
    assert result["n_blocks"] == 2
    assert result["diff"] == 25
    values, counts = np.unique(boot, return_counts=True)
    np.testing.assert_array_equal(values, [-10, 25, 45])
    np.testing.assert_allclose(counts / 1000, [0.25, 0.5, 0.25], atol=0.06)
    np.testing.assert_allclose([result["lo"], result["hi"]], np.quantile(boot, [0.2, 0.8]))
    assert result["p_above_margin"] == np.mean(boot <= 25)
    assert result["p_below_margin"] == np.mean(boot >= 25)
    repeat = stats.paired_block_bootstrap(a, b, theta, t, n_boot=1000, seed=15)
    np.testing.assert_array_equal(boot, repeat["boot"])


def test_two_level_shape():
    theta, t = windows(500)
    b = np.broadcast_to(np.linspace(0, 30, t.size), (10, t.size))
    a = b + np.arange(10)[:, None]
    two = stats.two_level_bootstrap(a, b, theta, t, n_boot=500, seed=73)
    one = stats.paired_block_bootstrap(a.mean(0), b.mean(0), theta, t, n_boot=500)
    assert two["diff"] == pytest.approx(4.5)
    assert two["boot"].shape == (500,)
    assert two["hi"] - two["lo"] > one["hi"] - one["lo"]


def test_two_level_pairs_draws_and_shared_windows():
    # For each axis the first, both, or last member may be sampled.
    theta = np.zeros(2)
    t = np.array([0, 20])
    b = np.array([[40, 80], [10, 15]])
    a = b + [[0, 4], [20, 80]]
    result = stats.two_level_bootstrap(a, b, theta, t, n_boot=4000, seed=34)
    values, counts = np.unique(result["boot"], return_counts=True)
    np.testing.assert_array_equal(values, [0, 2, 4, 10, 20, 26, 42, 50, 80])
    np.testing.assert_allclose(
        counts / 4000, np.array([1, 2, 1, 2, 1, 4, 2, 2, 1]) / 16, atol=0.025
    )
    assert result["diff"] == 26


def test_holm():
    assert stats.holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    assert stats.holm([0.8, 0.6, 0.6]) == [1, 1, 1]
    assert stats.holm([]) == []


@pytest.mark.parametrize("bounds, expected", [
    ((1, 4), "closed"), ((6, 9), "open"), ((3, 7), "unresolved"),
    ((-9, -6), "closed"), ((5, 8), "unresolved"), ((2, 5), "unresolved"),
    ((np.nan, 4), "unresolved"), ((6, np.nan), "unresolved"),
    ((1, 5 - 1e-9), "unresolved"), ((5 + 1e-9, 8), "unresolved"),
])
def test_classify_gap(bounds, expected):
    assert stats.classify_gap(*bounds) == expected


CLOSED, OPEN, UNRESOLVED = (1, 4), (6, 9), (3, 7)


@pytest.mark.parametrize("gaps, expected", [
    ((OPEN, CLOSED, OPEN), "Behavioral supervision is necessary for HD information"),
    ((CLOSED, OPEN, OPEN),
     "The label-free code carries HD but is not an ordered ring; labels do more than calibrate"),
    ((CLOSED, CLOSED, OPEN), "Right topology, wrong metric: labels are needed only for calibration"),
    ((CLOSED, CLOSED, CLOSED), "Intrinsic geometry is sufficient at all three levels"),
    ((OPEN, CLOSED, UNRESOLVED), "Unresolved: no sufficiency claim"),
    ((OPEN, CLOSED, (np.nan, 4)), "Unresolved: no sufficiency claim"),
])
def test_decision_rule(gaps, expected):
    assert stats.decision_row(*gaps) == expected


def test_two_level_exact_margin_counts_in_both_tails():
    # Normalize after counting draws: fractions such as 1/11 can perturb a tie.
    theta = np.random.default_rng(345).uniform(0, 2 * np.pi, 20)
    b = np.zeros((11, 20))
    result = stats.two_level_bootstrap(b + 5, b, theta, np.arange(20), n_boot=128)
    assert result["p_above_margin"] == result["p_below_margin"] == 1
