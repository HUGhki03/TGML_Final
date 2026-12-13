"""Analytic and independent numerical checks for the exploratory curvature analysis."""

import numpy as np
import pytest
from scipy.special import ellipe

from tgml.curvature import fourier_curve_geometry
from tgml.decoders import harmonics

TAU = 2 * np.pi


@pytest.mark.parametrize("radius, angle, sign", [(1, 0, 1), (2.7, 1.3, -1), (0.3, -2.4, 1)])
def test_circle(radius, angle, sign):
    c, s = np.cos(angle), np.sin(angle)
    coefs = np.vstack(([8, -3], radius * np.array([[c, s], [-s * sign, c * sign]])))
    g = fourier_curve_geometry(coefs)
    assert g["length"] == pytest.approx(TAU * radius, abs=1e-6)
    assert g["signed_area"] == pytest.approx(sign * np.pi * radius**2, abs=1e-6)
    assert g["total_abs_curvature"] == pytest.approx(1, abs=1e-6)
    assert g["isoperimetric_quotient"] == pytest.approx(1, abs=1e-6)
    assert g["turning_number"] == pytest.approx(sign, abs=1e-6)
    assert g["curvature_cv"] == pytest.approx(0, abs=1e-6)
    assert g["max_step_rad"] == pytest.approx(TAU / 4320, abs=1e-6)
    assert g["min_speed_ratio"] == pytest.approx(1, abs=1e-6)
    for field, expected in (("arc_share", np.full(12, 1 / 12)),
                            ("sector_turning", np.full(12, sign / 12)),
                            ("speed", np.full(4320, radius)),
                            ("curvature", np.full(4320, sign / radius)),
                            ("theta_grid", np.arange(4320) * TAU / 4320)):
        np.testing.assert_allclose(g[field], expected, atol=1e-6, rtol=0)


def test_ellipse_and_sector_boundaries():
    g = fourier_curve_geometry(np.array([[0, 0], [2, 0], [0, 1]]))
    length = 8 * ellipe(0.75)
    assert g["length"] == pytest.approx(length, abs=1e-6)
    assert g["isoperimetric_quotient"] == pytest.approx(8 * np.pi**2 / length**2, abs=1e-6)
    assert g["turning_number"] == pytest.approx(1, abs=1e-6)
    assert g["total_abs_curvature"] == pytest.approx(1, abs=1e-6)
    # The first quadrant is symmetric to the reversed second quadrant.
    np.testing.assert_allclose(g["arc_share"][:3], g["arc_share"][5:2:-1], atol=1e-6)
    assert g["sector_turning"][0] == pytest.approx(np.arctan(2 / np.sqrt(3)) / TAU, abs=1e-6)
    assert sum(g["sector_turning"]) == pytest.approx(1, abs=1e-6)
    speed = np.sqrt(1 + 3 * np.sin(g["theta_grid"])**2)
    kappa = 2 / speed**3
    expected_cv = np.sqrt(np.average((kappa * length / TAU - 1)**2, weights=speed))
    assert g["curvature_cv"] == pytest.approx(expected_cv, abs=1e-6)


def test_limacon_with_inner_loop():
    g = fourier_curve_geometry(np.array([[1, 0], [1, 0], [0, 1], [1, 0], [0, 1]]))
    assert g["turning_number"] == pytest.approx(2, abs=1e-6)
    assert g["total_abs_curvature"] == pytest.approx(2, abs=1e-6)
    assert g["signed_area"] == pytest.approx(3 * np.pi, abs=1e-6)


def test_figure_eight():
    g = fourier_curve_geometry(np.array([[0, 0], [1, 0], [0, 0], [0, 0], [0, 0.5]]))
    assert g["turning_number"] == pytest.approx(0, abs=1e-6)
    assert g["total_abs_curvature"] == pytest.approx(1.5, abs=1e-4)
    assert g["isoperimetric_quotient"] == pytest.approx(0, abs=1e-9)
    assert g["curvature_cv"] is None


def test_embedded_circle():
    frame, _ = np.linalg.qr(np.random.default_rng(12).normal(size=(5, 2)))
    g = fourier_curve_geometry(np.vstack([np.zeros(5), frame.T]), n_sectors=8, n_grid=800)
    assert g["total_abs_curvature"] == pytest.approx(1, abs=1e-6)
    np.testing.assert_allclose(g["arc_share"], np.full(8, 1 / 8), atol=1e-6)
    np.testing.assert_allclose(g["curvature"], np.ones(800), atol=1e-6)
    for field in ("turning_number", "isoperimetric_quotient", "sector_turning",
                  "curvature_cv", "signed_area"):
        assert g[field] is None


def test_nonplanar_turning_agrees_with_fine_inscribed_polygon():
    coefs = np.random.default_rng(123).normal(size=(7, 4))
    vertices = harmonics(np.arange(200_000) * TAU / 200_000, 3) @ coefs
    edges = np.roll(vertices, -1, axis=0) - vertices
    edges /= np.linalg.norm(edges, axis=1, keepdims=True)
    dots = (edges * np.roll(edges, 1, axis=0)).sum(axis=1)
    turns = np.arccos(np.clip(dots, -1, 1)).sum() / TAU
    assert fourier_curve_geometry(coefs)["total_abs_curvature"] == pytest.approx(turns, abs=1e-3)


def test_random_curve_under_similarity_and_parameter_shift():
    rng = np.random.default_rng(43)
    coefs = rng.normal(size=(9, 2))
    theta = np.linspace(0, TAU, 100, endpoint=False)
    shift, angle = rng.uniform(0, TAU, size=2)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    z = rng.uniform(2, 5) * harmonics(theta + shift, 4) @ coefs @ rotation + rng.normal(size=2)
    transformed = np.linalg.lstsq(harmonics(theta, 4), z, rcond=None)[0]
    a, b = map(fourier_curve_geometry, (coefs, transformed))
    for field in ("turning_number", "isoperimetric_quotient", "total_abs_curvature"):
        tol = 1e-4 if field == "total_abs_curvature" else 1e-6
        assert abs(a[field]) == pytest.approx(abs(b[field]), abs=tol)


@pytest.mark.parametrize("sectors, grid", [(12, 0), (12, -12), (12, 13), (0, 12), (1, 12.5)])
def test_invalid_grid(sectors, grid):
    with pytest.raises(ValueError):
        fourier_curve_geometry(np.array([[0, 0], [1, 0], [0, 1]]), sectors, grid)


@pytest.mark.parametrize("coefs", [
    np.ones(3), np.ones((3, 2, 2)), np.ones((4, 2)), np.ones((3, 1)),
    np.ones((1, 2)), np.zeros((5, 3)), [[np.inf, 0], [1, 0], [0, 1]],
    [[0, np.nan], [1, 0], [0, 1]], [[0, 0], [1, 0], [0, 1e-15]],
])
def test_invalid_coefficients_or_singular_curve(coefs):
    with pytest.raises(ValueError):
        fourier_curve_geometry(coefs)
