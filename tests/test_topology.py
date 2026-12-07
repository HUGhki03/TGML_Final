"""Synthetic controls for the population audit, topology and surrogates."""

import numpy as np
import pytest

from tgml.config import load_config


TAU = 2 * np.pi


@pytest.fixture(scope="module")
def cfg():
    return load_config(smoke=True)


@pytest.fixture(scope="module")
def ring():
    rng = np.random.default_rng(401)
    theta = np.cumsum(rng.normal(0, 0.16, 3000)) % TAU
    pd = np.arange(31) * TAU / 31
    rates = 8 * np.exp(2 * (np.cos(theta[:, None] - pd) - 1))
    return rng.poisson(rates), theta


def test_circle_one_dominant_loop(cfg):
    from tgml.topology import loop_stats

    rng = np.random.default_rng(402)
    a = np.arange(800) * TAU / 800
    basis, _ = np.linalg.qr(rng.normal(size=(10, 2)))
    X = np.column_stack((np.cos(a), np.sin(a))) @ basis.T
    result = loop_stats(X + rng.normal(0, 0.02, X.shape), 1, cfg, False)
    assert result["ratio"] > 2
    life = np.diff(result["dgm1"], axis=1).ravel()
    np.testing.assert_allclose(result["lifetimes"], np.sort(life)[::-1])


def test_two_blobs_no_loop(cfg):
    from tgml.topology import loop_stats

    X = np.random.default_rng(403).normal(scale=0.12, size=(800, 6))
    X[400:, 0] += 6
    result = loop_stats(X, 1, cfg, False)
    assert max(result["lifetimes"], default=0) < 0.2 * 6 or result["ratio"] < 1.5


def test_density_filter_drops_20pct(ring, cfg):
    from tgml.topology import loop_stats

    X = np.sqrt(ring[0])
    assert abs(loop_stats(X, 3, cfg, True)["n_points"] - 0.8 * len(X)) <= 1
    assert loop_stats(X, 3, cfg, False)["n_points"] == len(X)


def test_maxmin_chooses_farthest_and_distinct_indices():
    from tgml.topology import maxmin

    X = np.array([[0.0], [2.0], [7.0], [10.0], [0.0]])
    idx = maxmin(X, len(X), 9)
    assert len(np.unique(idx)) == len(X)
    np.testing.assert_array_equal(idx, maxmin(X, len(X), 9))
    for i in range(1, len(X)):
        distances = np.abs(X - X[idx[:i]].T).min(axis=1)
        assert distances[idx[i]] == distances.max()


def test_null_destroys_ring(ring, cfg):
    from tgml.topology import loop_stats, unit_shift_null

    counts, _ = ring
    observed = loop_stats(np.sqrt(counts), 4, cfg, True)
    null = unit_shift_null(counts, 4, 10, cfg, True)
    assert null["ratio"].shape == null["max_lifetime"].shape == (10,)
    assert np.all(null["ratio"] < observed["ratio"])


def test_null_uses_independent_circular_lags(cfg):
    from tgml.topology import unit_shift_null

    counts = np.tile(np.arange(247)[:, None], (1, 7))
    captured = []

    def transform(shifted):
        captured.append(shifted.copy())
        return np.sqrt(shifted)

    unit_shift_null(counts, 6, 1, cfg, False, transform=transform)
    lags = (-captured[0][0]) % len(counts)
    assert np.unique(lags).size > 1
    assert np.all(np.minimum(lags, len(counts) - lags) >= 100)
    for u, lag in enumerate(lags):
        np.testing.assert_array_equal(captured[0][:, u], np.roll(counts[:, u], lag))


def test_unit_shift_null_rolls_on_complete_grid(cfg):
    from tgml.topology import loop_stats, unit_shift_null

    seed = 37
    counts = np.random.default_rng(23).integers(0, 20, size=(247, 5))
    valid = np.ones(len(counts), dtype=bool)
    valid[60:91] = False
    lag_min = int(np.ceil(cfg["topology"]["min_shift_s"] / cfg["data"]["bin_s"]))

    def rolled(grid):
        lags = np.random.default_rng(seed).integers(lag_min, len(grid) - lag_min + 1,
                                                    size=grid.shape[1])
        source = (np.arange(len(grid))[:, None] - lags) % len(grid)
        return grid[source, np.arange(grid.shape[1])]

    expected = rolled(counts)[valid]
    assert not np.array_equal(expected, rolled(counts[valid]))

    def check_input(shifted):
        np.testing.assert_array_equal(shifted, expected)
        return np.sqrt(shifted, dtype=np.float64)

    unit_shift_null(counts, seed, 1, cfg, False, transform=check_input, valid=valid)
    legacy = loop_stats(np.sqrt(rolled(counts), dtype=np.float64), seed, cfg, False)
    for output in (unit_shift_null(counts, seed, 1, cfg, False),
                   unit_shift_null(counts, seed, 1, cfg, False, valid=None)):
        np.testing.assert_array_equal(output["ratio"], [legacy["ratio"]])
        np.testing.assert_array_equal(output["max_lifetime"], [max(legacy["lifetimes"])])


def test_h1_audit_exports_pooled_and_per_seed_scores(tmp_path):
    import csv
    import json
    import subprocess
    import sys
    import yaml
    from tgml.config import project_root

    # Two fits exercise the spread that a single-seed smoke run cannot detect.
    cfg = load_config(smoke=True)
    cfg["seeds"]["n_seeds"] = 2
    cfg["decoders"]["tuning_harmonics_max"] = 1
    cfg["topology"]["n_shuffles"] = 1
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.safe_dump(cfg))
    subprocess.run([sys.executable, "experiments/h1_audit.py", "--smoke", "--config",
                    str(path), "--out", str(tmp_path), "--figdir", str(tmp_path)],
                   cwd=project_root(), check=True)

    payload = json.loads((tmp_path / "h1_table1.json").read_text())
    row, = payload["rows"]
    fits = payload["per_seed"]
    assert [fit["seed"] for fit in fits] == payload["provenance"]["seeds"]["0"]
    shares = [fit["supra_poisson_share_frac"] for fit in fits]
    assert len(set(shares)) == 2
    assert row["supra_poisson_share_frac"] == pytest.approx(np.mean(shares))
    csv_row, = csv.DictReader((tmp_path / "h1_table1.csv").read_text().splitlines())
    tex = (tmp_path / "h1_table1.tex").read_text()
    for key, label in [
        ("supra_poisson_share_frac", "Supra-Poisson share"),
        ("sqrt_total_share_frac", "Sqrt-count share"),
        ("supra_poisson_ci_low_frac", "95\\% CI, lower"),
        ("supra_poisson_ci_high_frac", "95\\% CI, upper"),
    ]:
        assert float(csv_row[key]) == pytest.approx(row[key])
        assert f"{label} (\\%) & {100 * row[key]:.1f}" in tex
    for key in ("supra_poisson_share_frac", "sqrt_total_share_frac", "equal_weight_r2",
                "poisson_surrogate_equal_weight_r2", "dreimac_rigid_mae_deg",
                "dreimac_monotone_mae_deg", "dreimac_radial_cv", "bayesian_mae_deg"):
        values = [fit[key] for fit in fits]
        assert row[f"seed_min_{key}"] == min(values)
        assert row[f"seed_max_{key}"] == max(values)
    assert f"[{100 * min(shares):.1f}--{100 * max(shares):.1f}]" in tex
    assert f"Radial CV & {row['dreimac_radial_cv']:.2e} [" in tex
    assert (row["wake_grid_windows"], row["tracking_valid_windows"]) == (9794, 9176)
    assert f"full test block (train / test) & {row['n_train']} / {row['n_test']}" in tex
    assert (f"density-filtered (train / test) & {row['coordinate_n_train']} / "
            f"{row['coordinate_n_test']}") in tex


def test_variance_share_synthetic():
    from tgml.audit import hd_variance_share

    rng = np.random.default_rng(404)
    theta = rng.uniform(0, TAU, 10000)
    pd = np.arange(8) * TAU / 8
    rates = 8 * np.exp(2 * (np.cos(theta[:, None] - pd) - 1))
    tr, te = np.arange(720), np.arange(720, len(theta))
    pure = hd_variance_share(rng.poisson(rates), theta, tr, te, k_max=3)
    gain = rng.lognormal(-0.32, 0.8, (len(theta), 1))
    noisy = hd_variance_share(rng.poisson(rates * gain), theta, tr, te, k_max=3)
    assert pure["supra_poisson_share"] > 0.9
    assert noisy["supra_poisson_share"] < pure["supra_poisson_share"]
    assert np.all((pure["K"] >= 1) & (pure["K"] <= 3))
    assert pure["K"].shape == (8,)


def test_audit_scores_heldout_variance_with_unit_and_pooled_weights():
    from tgml.audit import hd_variance_share

    # Constant training counts make both fitted curves known at every angle.
    theta = np.arange(36) * TAU / 7
    counts = np.tile([1, 1], (36, 1))
    counts[-4:] = [[0, 0], [0, 16], [4, 0], [4, 16]]
    result = hd_variance_share(counts, theta, np.arange(32), np.arange(32, 36), 1)
    assert result["supra_poisson_share"] == pytest.approx(1 - 108 / 58)
    assert result["sqrt_total_share"] == pytest.approx(-0.2)
    assert result["equal_weight_r2"] == pytest.approx(-0.125)


def test_poisson_surrogate_only_fits_training_rows(ring):
    from tgml.audit import poisson_surrogate

    counts, theta = ring
    counts = counts[:, :3].copy()
    tr = np.arange(720)
    simulated = poisson_surrogate(counts, theta, tr[::-1], 405, k_max=2)
    for u in range(3):
        offset = np.cos(theta[720:] - u * TAU / 31)
        assert simulated[720:, u][offset > 0.8].mean() > 4
        assert simulated[720:, u][offset < -0.8].mean() < 1
    counts[720:] = 0
    np.testing.assert_array_equal(simulated, poisson_surrogate(counts, theta, tr, 405, 2))
    assert simulated.shape == counts.shape
    assert simulated.dtype.kind in "iu"
    assert simulated.min() >= 0


def test_surrogate_symmetry():
    from tgml.surrogate import preferred_directions, symmetrized_surrogate

    rng = np.random.default_rng(406)
    theta = rng.uniform(0, TAU, 32000)
    rates = 9 * np.exp(2 * (np.cos(theta[:, None] - [0.3, 0.5, 4.1]) - 1))
    counts = rng.poisson(rates)
    tr = np.arange(720)
    simulated = symmetrized_surrogate(counts, theta, tr, 7, n_units=31)
    counts[720:] = 0
    repeated = symmetrized_surrogate(counts, theta, tr, 7, n_units=31)
    np.testing.assert_array_equal(repeated, simulated)
    assert simulated.shape == (len(theta), 31)
    assert simulated.dtype.kind in "iu" and simulated.min() >= 0
    pd = np.sort(preferred_directions(simulated, theta) % TAU)
    steps = np.diff(np.r_[pd, pd[0] + TAU])
    np.testing.assert_allclose(np.rad2deg(steps), 360 / 31, atol=3)


def test_circular_coordinate_winds_once(ring, cfg):
    from tgml.topology import circular_coordinate

    counts, theta = ring
    kept, phi = circular_coordinate(np.sqrt(counts), 8, cfg)
    assert phi.shape == kept.shape == (2400,)
    assert np.all(np.diff(kept) > 0)
    assert np.all((0 <= phi) & (phi < TAU))
    bins = (theta[kept] / TAU * 24).astype(int)
    means = np.array([np.mean(np.exp(1j * phi[bins == b])) for b in range(24)])
    increments = np.angle(np.roll(means, -1) * means.conj())
    assert abs(increments.sum() / TAU) == pytest.approx(1)


def test_audit_preserves_signed_poisson_floor_correction():
    from tgml.audit import hd_variance_share

    counts = np.ones((36, 1), dtype=int)
    counts[-4:, 0] = [0, 1, 0, 1]
    theta = np.arange(36) * TAU / 7
    result = hd_variance_share(counts, theta, np.arange(32), np.arange(32, 36), 1)
    # Test variance 0.25, mean 0.5, squared error 0.5.
    assert result["supra_poisson_share"] == pytest.approx(1)


@pytest.mark.parametrize("peak, complete_cover", [(1.0, False), (1.5, True)])
def test_circular_coordinate_reports_landmark_coverage(cfg, peak, complete_cover):
    from ripser import ripser
    from scipy.spatial import cKDTree
    from sklearn.decomposition import PCA
    from tgml.topology import circular_coordinate_report, maxmin

    rng = np.random.default_rng(4600)
    theta = np.cumsum(rng.normal(0, 0.16, 3000))
    directions = np.arange(31) * TAU / 31
    rates = peak * np.exp(2 * (np.cos(theta[:, None] - directions) - 1))
    X = np.sqrt(rng.poisson(rates), dtype=np.float64)
    report = circular_coordinate_report(X, 8, cfg)
    kept, phi = report["kept"], report["coord"]
    assert kept.shape == phi.shape == (2400,)

    # Measure distances in retained-row order independently of DREiMac's permutation.
    params = cfg["topology"]
    cloud = PCA(params["pca_dims"], svd_solver="full").fit_transform(X)[kept]
    landmarks = cloud[maxmin(cloud, params["n_landmarks"], 8)]
    nearest = cKDTree(landmarks).query(cloud)[0]
    bars = ripser(landmarks, coeff=41)["dgms"][1]
    death = bars[np.argmax(bars[:, 1] - bars[:, 0]), 1]
    radius = report["cover_radius"]
    assert 0 < radius <= death / 2
    uncovered = nearest >= radius
    np.testing.assert_array_equal(uncovered, nearest >= death / 2)
    np.testing.assert_array_equal(np.isnan(phi), uncovered)
    assert report["n_uncovered"] == uncovered.sum()
    assert (report["n_uncovered"] == 0) == complete_cover
    assert np.all((phi[~uncovered] >= 0) & (phi[~uncovered] < TAU))


def test_audit_constant_scoring_unit():
    from tgml.audit import hd_variance_share

    train, test = np.arange(720), np.arange(720, 2320)
    theta = np.arange(2320) * TAU / 30
    counts = np.ones((2320, 2), dtype=int)
    counts[test, 0] = 2
    counts[test[::2], 1] = 0
    counts[test[1::2], 1] = 4
    result = hd_variance_share(counts, theta, train, test, 1)
    # Only the varying unit has a defined R² (sqrt-count variance and MSE both 1).
    assert result["equal_weight_r2"] == pytest.approx(0, abs=1e-12)
    assert result["n_constant_units"] == 1
    assert result["sqrt_total_share"] == pytest.approx(-(np.sqrt(2) - 1) ** 2)
    # The constant unit adds its MSE of 1. The varying unit adds 5 - 2
    # to the residual and supplies the entire denominator of 4 - 2.
    assert result["supra_poisson_share"] == pytest.approx(-1)
    all_constant = hd_variance_share(counts[:, :1], theta, train, test, 1)
    assert all_constant["n_constant_units"] == 1
    for key in ("equal_weight_r2", "sqrt_total_share", "supra_poisson_share"):
        assert np.isnan(all_constant[key])


def test_perfectly_predicted_constant_units_preserve_pooled_share():
    from tgml.audit import hd_variance_share

    train, test = np.arange(720), np.arange(720, 2320)
    theta = np.arange(2320) * TAU / 30
    counts = np.full((len(theta), 3), 2)
    counts[test[::2], 0] = 0
    counts[test[1::2], 0] = 4
    shares = [
        hd_variance_share(counts[:, :width], theta, train, test, 1)["supra_poisson_share"]
        for width in (1, 2, 3)
    ]
    np.testing.assert_allclose(shares, 0, atol=1e-12)


def test_uint8_counts_match_int64_in_audit_and_null(ring, cfg):
    from tgml.audit import hd_variance_share
    from tgml.topology import unit_shift_null

    counts, theta = ring
    counts, theta = counts[:1000, :8], theta[:1000]
    train, test = np.arange(720), np.arange(720, len(theta))
    for run in (lambda y: hd_variance_share(y, theta, train, test, 2),
                lambda y: unit_shift_null(y, 12, 1, cfg, False)):
        reference = run(counts.astype(np.int64))
        result = run(counts.astype(np.uint8))
        for key, expected in reference.items():
            np.testing.assert_array_equal(result[key], expected)


def test_flat_nonzero_tuning_curve_has_zero_direction():
    from tgml.surrogate import preferred_directions

    theta = np.repeat((np.arange(72) + 0.5) * TAU / 72, 5)
    counts = np.tile([1, 0, 0, 0, 0], 72)[:, None]
    assert preferred_directions(counts, theta)[0] == 0.0


@pytest.mark.parametrize("n_units", [1, 31])
def test_opposite_peaks_choose_first_maximal_bin(n_units):
    from tgml.surrogate import preferred_directions

    centers = (np.arange(72) + 0.5) * TAU / 72
    counts = np.zeros((72, n_units), dtype=int)
    counts[[5, 41]] = 1
    np.testing.assert_array_equal(preferred_directions(counts, centers), centers[5])
    directions, rules = preferred_directions(counts, centers, return_rule=True)
    np.testing.assert_array_equal(directions, np.full(n_units, centers[5]))
    np.testing.assert_array_equal(rules, ["argmax"] * n_units)


def test_peaks_straddling_origin_return_half_open_direction():
    from tgml.surrogate import preferred_directions

    centers = (np.arange(72) + 0.5) * TAU / 72
    counts = np.zeros((72, 1), dtype=int)
    counts[[0, -1]] = 1
    direction = preferred_directions(counts, centers)[0]
    assert 0 <= direction < TAU
    assert np.cos(direction) == pytest.approx(1)


def test_surrogate_reports_training_curve_rules_for_latest_call():
    from tgml import surrogate

    centers = (np.arange(72) + 0.5) * TAU / 72
    curves = np.zeros((72, 3), dtype=int)
    curves[[5, 41], :2] = 10**9
    curves[41, :2] += [1, 100]
    curves[:, 2] = 2
    # Relative moment lengths fall on opposite sides of the 1e-8 threshold.
    directions, rules = surrogate.preferred_directions(curves, centers, return_rule=True)
    np.testing.assert_array_equal(rules, ["argmax", "moment", "flat"])
    assert directions[0] == centers[41]
    assert directions[2] == 0.0
    train = np.arange(len(centers))
    held_out = np.zeros_like(curves)
    held_out[0] = 10**9  # Including these rows would give all units a defined moment.
    counts = np.concatenate((curves, held_out))
    theta = np.tile(centers, 2)
    surrogate.symmetrized_surrogate(counts, theta, train, seed=8, n_units=5)
    assert surrogate.last_surrogate_info == {"n_moment": 1, "n_argmax": 1, "n_flat": 1}
    surrogate.symmetrized_surrogate(counts[:, 2:], theta, train, seed=8)
    assert surrogate.last_surrogate_info == {"n_moment": 0, "n_argmax": 0, "n_flat": 1}
