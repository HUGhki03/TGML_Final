"""Held-out code geometry and training-reference diagnostics."""

from importlib import import_module

import numpy as np
import pytest

from tgml.config import project_root


@pytest.fixture
def diagnostics(monkeypatch):
    monkeypatch.syspath_prepend(str(project_root()))
    return import_module("experiments.h2_code_diagnostics")


@pytest.mark.parametrize("turns", [1, -1, 2, -2])
def test_signed_winding_uses_paired_angles(diagnostics, turns):
    theta = np.random.default_rng(15).permutation(np.linspace(0, 2*np.pi, 360, endpoint=False))
    z = np.column_stack((np.cos(turns * theta), np.sin(turns * theta)))
    row = diagnostics._measure(z, theta, 90, 11)
    assert row["winding"] == turns
    assert row["ambiguous"] is False
    assert row["n_landmarks"] == 90


def test_lifetime_ratio_is_label_free_and_larger_for_ring(diagnostics):
    rng = np.random.default_rng(7)
    theta = np.linspace(0, 2*np.pi, 300, endpoint=False)
    ring = np.column_stack((np.cos(theta), np.sin(theta))) + rng.normal(0, .03, (300, 2))
    blob = rng.normal(size=ring.shape)
    ring_row = diagnostics._measure(ring, None, 150, 10)
    assert ring_row["winding"] is None and ring_row["ambiguous"] is None
    assert ring_row["lifetime_ratio"] > diagnostics._measure(blob, theta, 150, 10)["lifetime_ratio"]
    assert ring_row["lifetime_ratio"] == diagnostics._measure(ring, theta[::-1], 150, 10)["lifetime_ratio"]


def test_summary_keeps_ambiguous_codes_in_denominator(diagnostics):
    def row(winding, ambiguous, ratio, model="ae"):
        return dict(coverage="natural", model=model, winding=winding, ambiguous=ambiguous,
                    lifetime_ratio=ratio)

    rows = [row(1, False, 2), row(-1, False, 3), row(0, True, 6), row(2, False, 4),
            row(None, None, 8, "phate_reference")]
    ae, reference = diagnostics._summarize(rows)
    assert ae["unit_winding_share"] == .5
    assert [ae[k] for k in ("ratio_min", "ratio_median", "ratio_max")] == [2, 3.5, 6]
    assert reference["unit_winding_share"] is None


def test_ratio_preserves_single_and_absent_loops(diagnostics):
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    single = diagnostics._measure(square, None, 50, 10)
    assert single["n_landmarks"] == 4 and single["lifetime_ratio"] == "inf"
    line = np.column_stack((np.arange(4), np.zeros(4)))
    assert diagnostics._measure(line, None, 50, 10)["lifetime_ratio"] is None
