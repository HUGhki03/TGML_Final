"""Post hoc curvature diagnostics on synthetic held-out arrays, without the NWB."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import x2_curvature as x2


@pytest.fixture
def sample():
    rng = np.random.default_rng(141)
    theta = np.linspace(0, 2 * np.pi, 2400, endpoint=False)
    test = np.arange(10, 10 + len(theta))
    ctx = SimpleNamespace(folds=[SimpleNamespace(test_idx=test)],
                          session=SimpleNamespace(theta=np.r_[np.zeros(10), theta]))
    archive = dict(f0_test_idx=test.copy(), f0_theta=theta.copy(), f0_arc_test_idx=test[::2])
    for s, y in enumerate((np.sin(theta), -np.sin(theta), 0.5 * np.sin(2 * theta))):
        z = np.column_stack([np.cos(theta), y]) + rng.normal(0, 0.01, (len(theta), 2))
        # The held-out windows outside H2's balanced sample must have no influence.
        z[1::2] = rng.normal(0, 100, z[1::2].shape)
        archive[f"f0_s{s}_natural_grae_code"] = z
    return ctx, archive


def test_measure_and_summary_use_individual_curves(sample):
    ctx, archive = sample
    theta, keep = x2._held_out(ctx, archive, 0)
    rows = []
    for s in range(3):
        code = archive[f"f0_s{s}_natural_grae_code"]
        row, _ = x2._measure(code, theta, keep, x2.h2.ARC_HARMONICS, 12)
        rows.append(row)
    assert [r["turning_rounded"] for r in rows] == [1, -1, 0]
    for r in rows[:2]:
        assert r["total_abs_curvature"] < 1.05
        assert r["isoperimetric_quotient"] > 0.95
        assert r["null_isoperimetric_quotient"] > 0.95
        assert sum(r["arc_share"]) == pytest.approx(1)
        assert sum(r["sector_turning"]) == pytest.approx(r["turning_number"])
    summary = x2._summarize(rows)
    assert summary["n_unit_turning"] == 2
    assert summary["turning_counts"] == {"1": 1, "-1": 1, "0": 1}
    # Opposite orientations would cancel if the coordinates had been averaged.
    q = [r["isoperimetric_quotient"] for r in rows]
    assert summary["isoperimetric_quotient"]["mean"] == pytest.approx(np.mean(q))
    assert summary["isoperimetric_quotient_unit_turning"]["mean"] == pytest.approx(np.mean(q[:2]))
    assert x2._summarize(rows[2:])["isoperimetric_quotient_unit_turning"] == {
        "mean": None, "min": None, "max": None}
    assert "curvature_cv" not in summary


def test_reference_circle_reuses_tangent_and_normal_residuals(sample):
    ctx, archive = sample
    theta, keep = x2._held_out(ctx, archive, 0)
    t = theta[keep]
    radial = np.column_stack([np.cos(t), np.sin(t)])
    tangent = np.column_stack([-np.sin(t), np.cos(t)])
    # High-frequency residuals are orthogonal to all fitted harmonics.
    rt = 0.4 * np.cos(10 * t)
    rn = 0.6 * np.sin(12 * t)
    code = np.zeros((len(theta), 2))
    code[keep] = (2 - rn[:, None]) * radial + rt[:, None] * tangent
    row, _ = x2._measure(code, theta, keep, 6, 12)
    phase = t + rt / 2
    reference = (2 + rn[:, None]) * np.column_stack([np.cos(phase), np.sin(phase)])
    from tgml.decoders import harmonics
    from tgml.curvature import fourier_curve_geometry
    coefs = np.linalg.lstsq(harmonics(t, 6), reference, rcond=None)[0]
    expected = fourier_curve_geometry(coefs)
    for name in ("isoperimetric_quotient", "total_abs_curvature"):
        assert row["null_" + name] == pytest.approx(expected[name], abs=1e-10)


def test_pair_by_fold_and_seed_index():
    def fit(k, s, q):
        return dict(fold=k, seed_index=s, isoperimetric_quotient=q, total_abs_curvature=2 - q,
                    turning_rounded=1, rms_residual_rel=1 - q)

    left = [fit(0, 0, 0.2), fit(0, 1, 0.7), fit(1, 0, 0.9)]
    right = [fit(1, 0, 0.6), fit(0, 0, 0.3), fit(0, 1, 0.5)]
    pair = x2._paired(left, right)
    assert pair["n_fits"] == 3
    assert pair["isoperimetric_quotient"] == pytest.approx(
        dict(mean=0.4 / 3, min=-0.1, max=0.3, n_positive=2))
    assert pair["total_abs_curvature"] == pytest.approx(
        dict(mean=-0.4 / 3, min=-0.3, max=0.1, n_positive=1))
    for bad in (right[:-1], right + right[:1]):
        with pytest.raises(ValueError):
            x2._paired(left, bad)


def test_unit_pair_requires_both_turns_but_scatter_includes_all():
    def fit(s, turn, q):
        return dict(fold=0, seed_index=s, turning_rounded=turn, isoperimetric_quotient=q,
                    total_abs_curvature=2 - q, rms_residual_rel=1 - q)

    left = [fit(0, 1, .7), fit(1, -1, .5), fit(2, 0, .8), fit(3, 1, .9)]
    right = [fit(3, -2, .1), fit(2, 1, .3), fit(1, 1, .6), fit(0, -1, .4)]
    pair = x2._paired(left, right)
    key = "isoperimetric_quotient_unit_turning"
    assert pair[key] == pytest.approx(dict(n_fits=2, mean=.1, min=-.1, max=.3, n_positive=1))
    assert pair["rms_residual_rel"] == pytest.approx(
        dict(mean=-.375, min=-.8, max=.1, n_positive=1))
    assert x2._paired(left[2:], right[:2])[key] == dict(
        n_fits=0, mean=None, min=None, max=None, n_positive=None)


def test_noise_gaps_use_own_reference_and_ordering_groups():
    def fit(turn, q, null_q, t, null_t, gap, scatter):
        return dict(turning_rounded=turn, isoperimetric_quotient=q,
                    null_isoperimetric_quotient=null_q, total_abs_curvature=t,
                    null_total_abs_curvature=null_t, ordering_gap_deg=gap,
                    rms_residual_rel=scatter)

    rows = [fit(1, .7, .8, 1.2, 1.1, -2., .1), fit(-1, .95, .9, 1.3, 1.5, 4., .3),
            fit(0, .4, .4, 1., 1., 12., .2)]
    summary = x2._summarize(rows)
    assert summary["noise_gap"][x2.Q] == pytest.approx(dict(min=-.05, n_below=1))
    assert summary["noise_gap"][x2.T] == pytest.approx(dict(min=-.2, n_above=1))
    assert summary["rms_residual_rel"] == pytest.approx(dict(mean=.2, min=.1, max=.3))
    assert summary["ordering_gap_deg"] == {
        "unit_turning": dict(n_fits=2, mean=1., min=-2., max=4.),
        "other_turning": dict(n_fits=1, mean=12., min=12., max=12.)}
    empty = dict(n_fits=0, mean=None, min=None, max=None)
    assert x2._summarize(rows[:2])["ordering_gap_deg"]["other_turning"] == empty
    rows[2]["ordering_gap_deg"] = None
    assert x2._summarize(rows)["ordering_gap_deg"]["other_turning"] == empty


@pytest.mark.parametrize("amplitude", [0., .6])
def test_relative_scatter_of_circle(sample, amplitude):
    ctx, archive = sample
    theta, keep = x2._held_out(ctx, archive, 0)
    radius = 3.
    r = radius + amplitude * np.sin(12 * theta)
    code = r[:, None] * np.column_stack([np.cos(theta), np.sin(theta)])
    code[~keep] = 100
    row, _ = x2._measure(code, theta, keep, 6, 12)
    assert row["rms_residual_rel"] == pytest.approx(amplitude / np.sqrt(2) / radius,
                                                  rel=.01, abs=1e-12)


def test_ordering_gap_wraps_and_balances_unequal_sectors():
    theta = np.deg2rad([15] * 10 + list(range(45, 360, 30)))
    monotone = theta + np.deg2rad([300] * 10 + [0] * 11)
    knn = theta - np.deg2rad(2)
    assert x2._ordering_gap(theta, monotone, knn, 12) == pytest.approx(60 / 12 - 2)
    assert x2._ordering_gap(theta, None, knn, 12) is None
    assert x2._ordering_gap(theta, monotone, None, 12) is None


def test_missing_poisson_prediction_preserves_other_x1_checks(tmp_path, monkeypatch, capsys):
    theta = np.deg2rad(np.arange(15, 360, 30))
    data = SimpleNamespace(fold=0, theta_test=theta, t_test=np.arange(len(theta)))
    ctx = SimpleNamespace(out=tmp_path, fit_times=[], folds=[SimpleNamespace(train_idx=[])],
                          session=SimpleNamespace(theta=theta), fold_ids=[0], seeds=[0],
                          cfg={"splits": {"n_sectors": 12}, "seeds": {"base": 1}})
    codes = {arm: np.column_stack([np.cos(theta), np.sin(theta)]) for arm in ("ae", "grae")}
    scores = {arm: dict.fromkeys(x2.x1.READOUTS, theta) for arm in codes}
    del scores["grae"]["monotone"]
    monkeypatch.setattr(x2.x1, "_surrogate_counts", lambda *args: None)
    monkeypatch.setattr(x2.h2, "_surrogate_data", lambda *args: data)
    monkeypatch.setattr(x2.h2, "_score_population", lambda *args, **kw: (scores, codes, {}))
    records = []
    refit = x2._poisson_codes(ctx, data, None, 1, records)
    assert x2._ordering_gap(theta, *refit["poisson_grae"][1:], 12) is None
    assert x2._ordering_gap(theta, *refit["poisson_ae"][1:], 12) == 0
    reference = {arm: {"asymmetric_poisson": dict.fromkeys(x2.x1.READOUTS, 0)} for arm in codes}
    source = dict(provenance={"seeds": {"0": [1]}}, sb_mae_deg=reference)
    path = tmp_path / f"{x2.x1.STEM}.json"
    path.write_text(json.dumps(source))
    x2._check_x1(ctx, records)
    assert "matched 7 stored summaries" in capsys.readouterr().out
    reference["ae"]["asymmetric_poisson"]["knn"] = 1
    path.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="refit differs"):
        x2._check_x1(ctx, records)


@pytest.mark.parametrize("name", ["f0_test_idx", "f0_theta", "f0_arc_test_idx"])
def test_reject_misaligned_archive(sample, name):
    ctx, archive = sample
    archive[name][0] = -1
    with pytest.raises(ValueError, match="fold 0"):
        x2._held_out(ctx, archive, 0)


def test_all_primary_shares_checked_by_derived_seed():
    base = dict(fold=1, seed=5842, coverage="natural")
    share = [0.4, 0.6]
    observed = [dict(**base, seed_index=2, model=model, harmonics=x2.h2.ARC_HARMONICS,
                     arc_share=share) for model in ("ae", "grae", "surrogate_grae", "poisson_ae")]
    rings = {name: [dict(**base, seed_index=2, arc_share=vec)] for name, vec in
             (("recorded", share), ("symmetrized", share[::-1]))}
    stored = [dict(**base, model=r["model"], m=share, F_s=share if i < 2 else share[::-1])
              for i, r in enumerate(observed[:3])]
    x2._check_shares(observed, rings, stored)
    for change in (dict(seed=2), dict(m=[0.401, 0.599]), dict(F_s=[0.403, 0.597])):
        with pytest.raises(ValueError):
            x2._check_shares(observed, rings, [dict(stored[0], **change), *stored[1:]])
    with pytest.raises(ValueError):
        x2._check_shares(observed, rings, stored[:-1])


def test_resolution_guard_includes_boundary():
    with pytest.raises(ValueError, match="step"):
        x2._geometry(np.array([[0, 0], [1, 0], [0, 1.e-4]]), 12)
