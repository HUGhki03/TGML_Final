"""Synthetic checks of the geometry, label budget, and count decoder references."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from tgml import readouts
from tgml.decoders import BayesDecoder, RidgeDecoder, harmonics
from tgml.readouts import RigidReadout, make_ladder, taubin_circle, winding_number


TAU = 2 * np.pi
CONFIG = {"readouts": {
    "rigid_harmonics": 4, "monotone_knots": 6, "knn_max_k": 10, "affine_alpha": 1.0,
}}


def _grid(n, offset=0.25):
    return (np.arange(n) + offset) * TAU / n


def _circle(theta):
    return np.column_stack((np.cos(theta), np.sin(theta)))


def _mae(theta, predictions):
    """Average the twelve sector-specific circular absolute errors in degrees."""
    sectors = np.floor((theta % TAU) * 12 / TAU).astype(int)
    error = np.rad2deg(np.abs(np.angle(np.exp(1j * (predictions - theta)))))
    assert predictions.shape == theta.shape
    assert np.all(np.bincount(sectors, minlength=12) > 0)
    return np.mean([error[sectors == sector].mean() for sector in range(12)])


def _fit_and_score(z, theta, labels, z_test, theta_test):
    ladder = make_ladder(CONFIG)
    assert set(ladder) == {"rigid", "monotone", "knn", "affine"}
    errors = {}
    for name, readout in ladder.items():
        assert readout.fit(z, z[labels], theta[labels]) is readout
        errors[name] = _mae(theta_test, readout.predict(z_test))
    print("  ".join(f"{name}={value:.4f}" for name, value in errors.items()))
    return ladder, errors


def test_rigid_recovers_rotated_reflected_ring():
    rng = np.random.default_rng(4840)
    theta, theta_test = _grid(720), _grid(720, 0.73)
    center = np.array([3.0, -2.0])

    def code(angle):
        return center + _circle(1.1 - angle) + rng.normal(0, 0.05, (len(angle), 2))

    ladder, err = _fit_and_score(code(theta), theta, slice(None, None, 12),
                                 code(theta_test), theta_test)
    assert ladder["rigid"].s_ == -1
    assert ladder["monotone"].s_ == -1
    np.testing.assert_allclose(ladder["rigid"].center_, center, atol=0.015)
    assert err["rigid"] < 3


@pytest.fixture
def warped_ring():
    rng = np.random.default_rng(4841)
    theta, theta_test = _grid(720), _grid(720, 0.73)

    def code(angle):
        noise = rng.normal(0, 0.02, (len(angle), 2))
        return _circle(angle + 0.4 * np.sin(angle)) + noise

    z, z_test = code(theta), code(theta_test)
    ladder, errors = _fit_and_score(z, theta, slice(None), z_test, theta_test)
    return ladder, errors, z_test


def test_warped_ring_separates_rigid_from_monotone(warped_ring):
    _, err, _ = warped_ring
    assert err["rigid"] > 10
    assert err["monotone"] < 8
    assert err["rigid"] - err["monotone"] > 5
    assert err["knn"] < 5


def test_monotone_is_monotone(warped_ring):
    ladder, _, z = warped_ring
    rigid, monotone = ladder["rigid"], ladder["monotone"]
    assert rigid.s_ == 1
    assert monotone.increments_.shape == (6,)
    assert np.all(monotone.increments_ > 0)
    assert np.isclose(monotone.increments_.sum(), 1)
    order = np.argsort(rigid.arc_coordinate(z))
    along_ring = np.unwrap(monotone.predict(z[order]))
    assert np.all(np.diff(along_ring) >= -1e-12)
    assert along_ring[-1] - along_ring[0] > 0.99 * TAU


def test_scrambled_code_fails_ladder():
    theta, theta_test = _grid(720), _grid(720, 0.73)
    permutation = np.random.default_rng(4842).permutation(12)

    def code(angle):
        sector = np.floor(angle * 12 / TAU).astype(int)
        return _circle(angle + (permutation[sector] - sector) * TAU / 12)

    _, err = _fit_and_score(
        code(theta), theta, slice(None), code(theta_test), theta_test
    )
    assert err["rigid"] > 40
    assert err["monotone"] > 40
    assert err["knn"] < 20


def test_collapsed_code_finite():
    theta, theta_test = _grid(720), _grid(720, 0.73)
    z, z_test = 1e-6 * _circle(theta), 1e-6 * _circle(theta_test)
    # Asymmetric coverage exposes a scale-dependent ridge fit.
    labels = np.arange(0, 360, 6)
    ladder, err = _fit_and_score(z, theta, labels, z_test, theta_test)
    assert all(np.isfinite(list(err.values())))
    assert err["rigid"] < 5
    affine = make_ladder(CONFIG)["affine"]
    affine.fit(z * 1e6, z[labels] * 1e6, theta[labels])
    np.testing.assert_allclose(_circle(ladder["affine"].predict(z_test)),
                               _circle(affine.predict(z_test * 1e6)), atol=1e-10)


@pytest.mark.parametrize(("n_lab", "k"), [(12, 1), (48, 4), (720, 10)])
def test_knn_k_rule(n_lab, k):
    theta, theta_test = _grid(720), _grid(720, 0.73)
    ladder, _ = _fit_and_score(_circle(theta), theta, slice(None, None, 720 // n_lab),
                               _circle(theta_test), theta_test)
    assert ladder["knn"].k_ == k
    # The neighbors straddle the angular seam, including for even k.
    at_seam = ladder["knn"].predict(np.array([[1, 0]]))[0]
    assert abs(np.angle(np.exp(1j * at_seam))) < TAU / n_lab


@pytest.mark.parametrize("offset", [0.0, 0.25, 0.5, 0.75])
def test_winding_number(offset):
    theta = np.sort(np.r_[0.0, _grid(719, offset)])
    z = _circle(theta)
    assert winding_number(z, theta) == 1
    assert winding_number(z[:, ::-1], theta) == -1
    assert winding_number(_circle(2 * theta), theta) == 2
    noisy = z + np.random.default_rng(4844).normal(0, 0.1, z.shape)
    assert winding_number(noisy, theta) == 1

    eight = np.column_stack((np.sin(theta), np.sin(2 * theta)))
    assert winding_number(eight, theta) == 0
    report = readouts.winding_report(eight, theta)
    assert report["ambiguous"] is True
    assert report["min_radius_ratio"] < 0.05
    assert np.pi - 0.05 <= report["max_abs_increment"] <= np.pi


@pytest.mark.parametrize("phase", [0, np.pi / 2, 3 * np.pi / 2])
def test_winding_figure_eight_with_nonuniform_sampling(phase):
    a = _grid(719)
    theta = np.r_[0., (a + 0.1 * np.sin(a) + phase) % TAU]
    z = np.column_stack((np.sin(theta), np.sin(2 * theta)))
    report = readouts.winding_report(z, theta)
    assert report["winding"] == 0
    assert report["ambiguous"] is True
    assert report["min_edge_radius_ratio"] < 0.05


def test_winding_checks_closing_chord():
    # Only the last-to-first chord approaches the center of this unit circle.
    z = _circle(np.array([0., 0., np.pi / 2, np.pi - 0.08]))
    report = readouts.winding_report(z, _grid(4), n_bins=4)
    assert report["ambiguous"] is True
    assert report["max_abs_increment"] == pytest.approx(np.pi - 0.08)
    assert report["min_edge_radius_ratio"] == pytest.approx(np.sin(0.04))


@pytest.mark.parametrize("radius", [0.0, 5e-13])
def test_winding_collapsed_code(radius):
    theta = _grid(720)
    z = [0.1, 0.2] + radius * _circle(theta)
    assert readouts.winding_report(z, theta) == {
        "winding": 0, "ambiguous": True, "min_edge_radius_ratio": 0.0,
        "min_radius_ratio": 0.0, "max_abs_increment": 0.0,
    }


@pytest.mark.parametrize(("opposite_radius", "winding"), [(0.8, 1), (0.96, 0)])
def test_winding_report_conditional_mean_radius(opposite_radius, winding):
    # Opposite vectors in each bin cancel as unit directions, but their
    # Cartesian mean traces a square whose radius depends on their lengths.
    theta = _grid(4)
    square = _circle(theta)
    z = np.vstack((square, -opposite_radius * square)) + [3.0, -2.0]
    report = readouts.winding_report(z, np.tile(theta, 2), n_bins=4)
    rms = np.sqrt((1 + opposite_radius**2) / 2)
    # The closest point on each side is the midpoint, one apothem from center.
    edge_ratio = (1 - opposite_radius) / (2 * np.sqrt(2) * rms)
    assert report == {
        "winding": winding,
        "ambiguous": winding == 0,
        "min_edge_radius_ratio": pytest.approx(edge_ratio),
        "min_radius_ratio": pytest.approx(edge_ratio),
        "max_abs_increment": pytest.approx(np.pi / 2),
    }


def test_taubin_circle_asymmetric_noisy_arc():
    # Reference from the four-coefficient generalized eigenproblem minimizing
    # sum(f**2)/sum(||grad f||**2), f = a*(x**2+y**2) + b*x + c*y + d.
    z = np.array([[1, 0], [0.7, 0.6], [0.1, 1.2], [-0.5, 0.8],
                  [-1.3, 0.3], [-0.7, -0.6]])
    center, radius = taubin_circle(z)
    np.testing.assert_allclose(center, [-0.11805077, 0.10260843], atol=1e-8)
    assert radius == pytest.approx(1.02709274)


def test_rigid_uses_unlabeled_curve_for_arc_length():
    # Compare with a dense polygonal reference on a ring of known polar radius.
    psi = _grid(720, 0)
    dense = np.linspace(0, TAU, 50_001)
    center = np.array([4.0, -1.5])

    def curve(angle):
        return center + (1 + 0.45 * np.cos(2 * angle))[:, None] * _circle(angle)

    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve(dense), axis=0), axis=1))]
    true_u = np.interp(psi, dense, length / length[-1])
    z = curve(psi)
    labels = np.arange(0, 180, 6)
    rigid = RigidReadout().fit(z, z[labels], TAU * true_u[labels])
    alt = RigidReadout().fit(z, z[labels], -TAU * true_u[labels])
    u = rigid.arc_coordinate(z)
    assert np.all((0 <= u) & (u < 1))
    np.testing.assert_allclose(_circle(TAU * u), _circle(TAU * true_u), atol=2e-5)
    np.testing.assert_array_equal(u, alt.arc_coordinate(z))
    np.testing.assert_allclose(rigid.radial_cv(z), 0.45 / np.sqrt(2))
    circle_center, radius = taubin_circle(center + 2 * _circle(psi))
    np.testing.assert_allclose(circle_center, center)
    assert radius == pytest.approx(2)
    print(f"rigid={_mae(TAU * true_u, rigid.predict(z)):.4f}")


def test_bayes_decoder_synthetic():
    rng = np.random.default_rng(4843)
    theta = rng.uniform(0, TAU, 3000)
    preferred = _grid(31)
    rates = 8 * np.exp(2 * (np.cos(theta[:, None] - preferred) - 1))
    counts = rng.poisson(rates)
    train, test = slice(2000), slice(2000, None)
    bayes = BayesDecoder().fit(counts[train], theta[train])
    ridge = RidgeDecoder().fit(counts[train], theta[train])
    err_b = _mae(theta[test], bayes.predict(counts[test]))
    err_r = _mae(theta[test], ridge.predict(counts[test]))
    print(f"Bayes={err_b:.4f}  ridge={err_r:.4f}")
    assert bayes.rate_grid_.shape == (360, 31)
    assert np.all(bayes.rate_grid_ > 0)
    assert bayes.K_.shape == (31,)
    assert np.all((1 <= bayes.K_) & (bayes.K_ <= 8))
    assert err_b < 10
    assert err_r < 20
    reference = Ridge(alpha=1).fit(np.sqrt(counts[train]), _circle(theta[train]))
    xy = reference.predict(np.sqrt(counts[test]))
    np.testing.assert_allclose(_circle(ridge.predict(counts[test])),
                               _circle(np.arctan2(xy[:, 1], xy[:, 0])), atol=1e-10)


def test_poisson_selects_harmonics_per_unit_and_handles_silent_units():
    theta = np.tile(_grid(180), 3)
    # A second harmonic reverses across chunks in cell 0; cell 1 has a stable third.
    drift = np.repeat([-0.7, 0.7, 0.7], 180)
    drifting = np.cos(theta) + drift * np.cos(2 * theta)
    counts = np.column_stack((np.round(25 * np.exp(drifting)),
                              np.round(25 * np.exp(np.sin(3 * theta))),
                              np.zeros_like(theta)))
    bayes = BayesDecoder(k_max=3, n_bins=72).fit(counts, theta)
    assert bayes.K_[1] == 3
    assert bayes.K_[0] == 1
    assert bayes.K_[2] == 1
    assert np.all(bayes.rate_grid_[:, 2] == bayes.rate_grid_[0, 2])
    assert np.all(bayes.rate_grid_[:, 2] > 0)
    np.testing.assert_allclose(harmonics(np.array([0, np.pi / 2]), 2),
                               [[1, 1, 0, 1, 0], [1, 0, 1, -1, 0]], atol=1e-15)
