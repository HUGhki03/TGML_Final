"""Wall-clock folds, exact training quotas, and label subsets."""

import numpy as np
import pytest

from tgml.splits import label_mask, make_folds, sample_training, sector_of


def test_folds_disjoint_and_guarded():
    # Sparse observations, with samples exactly on both guard limits.
    t = np.array([5, 79, 80, 81, 100, 101, 199, 200, 219, 220, 300,
                  379, 380, 381, 400, 401, 499], dtype=float)
    folds = make_folds(t, t_start=0, t_stop=500)
    assert len(folds) == 5
    for k, fold in enumerate(folds):
        assert fold.k == k
        val = (k + 1) % 5
        np.testing.assert_array_equal(t[fold.test_idx], t[t // 100 == k])
        np.testing.assert_array_equal(t[fold.val_idx], t[t // 100 == val])
        train = ~np.isin(t // 100, [k, val])
        for boundary in range(1, 5):
            if (boundary - 1 in (k, val)) != (boundary in (k, val)):
                train &= abs(t - 100 * boundary) >= 20
        np.testing.assert_array_equal(fold.train_idx, np.flatnonzero(train))
        for idx in (fold.train_idx, fold.val_idx, fold.test_idx):
            assert idx.dtype == np.int64
            assert np.all(np.diff(idx) > 0)


def test_default_fold_extent():
    t = np.array([10, 11, 12, 13, 14, 18, 19], dtype=float)
    folds = make_folds(t, guard_s=0)
    expected = [[10, 11], [12, 13], [14], [], [18, 19]]
    for fold, times in zip(folds, expected, strict=True):
        np.testing.assert_array_equal(t[fold.test_idx], times)


def test_sector_boundaries():
    angles = np.deg2rad([-1, 0, 29.999, 30, 270, 359, 360, 390.1])
    np.testing.assert_array_equal(sector_of(angles), [11, 0, 0, 1, 9, 11, 0, 1])


@pytest.mark.parametrize("design", ["natural", "balanced", "13to1"])
def test_sample_designs(design):
    # Exclude alternating rows to detect sampling outside the training pool.
    true_sector = np.repeat(np.arange(12), 200)
    theta = np.deg2rad(15 + 30 * true_sector)
    train_idx = np.arange(1, theta.size, 2)
    draw = sample_training(train_idx, theta, design, 720, seed=177, placement=1)
    assert draw.shape == (720,)
    assert np.all(np.diff(draw) > 0)
    assert np.isin(draw, train_idx).all()
    repeat = sample_training(train_idx, theta, design, 720, seed=177, placement=1)
    np.testing.assert_array_equal(draw, repeat)
    if design == "natural":
        relabeled = sample_training(train_idx, theta[::-1], design, 720, seed=177)
        np.testing.assert_array_equal(draw, relabeled)
    else:
        sizes = np.bincount(true_sector[draw], minlength=12)
        expected = [60] * 12 if design == "balanced" else [78] * 3 + [6] * 3 + [78] * 6
        np.testing.assert_array_equal(sizes, expected)


def test_balanced_infeasible_raises():
    sizes = [80] * 12
    sizes[4] = 59
    theta = np.deg2rad(15 + 30 * np.repeat(np.arange(12), sizes))
    with pytest.raises(ValueError, match="sector 4") as exc:
        sample_training(np.arange(theta.size), theta, "balanced", 720, seed=17)
    assert "59" in str(exc.value) and "60" in str(exc.value)


def test_sampling_uses_configured_quotas():
    cfg = {"splits": {"n_sectors": 4, "balanced_per_sector": 2,
                      "imbalanced": {"scarce_width": 2, "scarce_per_sector": 1,
                                     "common_per_sector": 3}}}
    groups = np.repeat(np.arange(4), 5)
    theta = np.deg2rad(45 + groups * 90)
    idx = np.arange(theta.size)
    for design, expected in [("balanced", [2, 2, 2, 2]), ("13to1", [3, 3, 1, 1])]:
        draw = sample_training(idx, theta, design, 8, seed=123, placement=1, cfg=cfg)
        np.testing.assert_array_equal(np.bincount(groups[draw]), expected)


def test_label_mask():
    for n_labels in (0, 12, 720):
        mask = label_mask(720, n_labels, 148)
        assert mask.shape == (720,) and mask.dtype == np.bool_
        assert mask.sum() == n_labels
        np.testing.assert_array_equal(mask, label_mask(720, n_labels, 148))
    with pytest.raises(ValueError):
        label_mask(4, 5, 11)


def test_real_fold_coverage(session):
    folds = make_folds(session.t, t_start=session.wake_start, t_stop=session.wake_stop)
    for fold in folds:
        size = np.bincount(sector_of(session.theta[fold.train_idx]), minlength=12)
        print(f"fold {fold.k}: train={fold.train_idx.size}, val={fold.val_idx.size}, "
              f"test={fold.test_idx.size}, min per sector={size.min()}")
        # Every sector is common in three of the four 13:1 placements.
        assert size.min() >= 78
