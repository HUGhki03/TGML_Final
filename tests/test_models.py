"""Synthetic checks of the model objectives, fits, and PHATE reference."""

import numpy as np
import pytest
import torch

from tgml.config import load_config
from tgml.splits import sector_of


def population(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Draw square-root counts from 31 von Mises tuned Poisson units."""
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0, 2 * np.pi, n)
    preferred = np.linspace(0, 2 * np.pi, 31, endpoint=False)
    rates = 8 * np.exp(2 * (np.cos(theta[:, None] - preferred) - 1))
    return np.sqrt(rng.poisson(rates)), theta


@pytest.mark.parametrize("s", [1, -1])
def test_loss_matches_cos(s):
    from tgml.models import hybrid_loss

    rng = np.random.default_rng(12)
    angle, theta = rng.uniform(-np.pi, np.pi, (2, 57))
    radius = rng.uniform(0.1, 2, len(angle))
    z = torch.from_numpy(
        radius[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
    )
    mask = np.arange(len(z)) % 3 != 0
    phi = rng.uniform(-np.pi, np.pi)
    target = torch.flip(z, [0])
    actual = hybrid_loss(
        z,
        z + 2,
        z,
        target,
        torch.tensor(theta),
        torch.tensor(mask),
        s,
        torch.tensor(phi, dtype=z.dtype),
        lam_g=0.3,
        lam_s=1.7,
    )
    expected = 4 + 0.3 * (z - target).square().mean().item()
    expected += 1.7 * (1 - np.cos(theta[mask] - s * angle[mask] - phi)).mean()
    assert actual.item() == pytest.approx(expected, abs=1e-5)


def test_weight_none_equals_uniform():
    from tgml.models import hybrid_loss

    z = torch.tensor([[0.0, 0.025], [0.0, -1.0], [-1.0, 0.0], [1.0, 0.0]])
    theta = torch.tensor([np.pi / 2, np.pi / 2, torch.nan, 0.0])
    mask = torch.tensor([True, True, False, True])
    args = (z, z, z, None, theta, mask, 1, torch.tensor(0.0))
    unweighted = hybrid_loss(*args, lam_g=0)
    assert unweighted.item() == pytest.approx((0.5 + 2 + 0) / 3)
    assert torch.equal(unweighted, hybrid_loss(*args, lam_g=0, weight=torch.ones(4)))
    weighted = hybrid_loss(*args, lam_g=0, weight=torch.tensor([2.0, 0.0, 10.0, 3.0]))
    assert weighted.item() == pytest.approx(1 / 5)


def test_hybrid_orientation():
    from tgml.models import orientation_from_reference, train_model

    theta = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    angle = 0.72 - theta
    y = np.column_stack((np.cos(angle), np.sin(angle)))
    mask = np.arange(len(y)) % 4 == 0
    theta[~mask] = np.nan
    s, phi = orientation_from_reference(y, theta, mask)
    assert s == -1
    assert phi == pytest.approx(0.72)
    x, _ = population(len(y), 1)
    fit = train_model(x, "hybrid", 5, 101, y, theta, mask)
    assert fit.s == -1
    assert 0 < abs(fit.phi - phi) < 0.006


@pytest.mark.parametrize("name", ["ae", "grae"])
def test_label_free_arms_ignore_theta(name):
    from tgml.models import train_model

    x, theta = population(80, 9)
    x -= x.mean(axis=0)
    y = x[:, :2]
    mask = np.arange(len(x)) % 2 == 0
    base = train_model(x, name, 4, 12, y_ref=y)
    for angles, labels in [
        (theta, mask),
        (theta[::-1].copy(), ~mask),
        (object(), object()),
    ]:
        fit = train_model(x, name, 4, 12, y, angles, labels, sup_weight=object())
        assert base.loss_curve == fit.loss_curve
        for a, b in zip(base.model.parameters(), fit.model.parameters(), strict=True):
            assert torch.equal(a, b)


def test_seed_determinism():
    from tgml.models import train_model

    x, _ = population(80, 9)
    x -= x.mean(axis=0)
    first = train_model(x, "ae", 6, 12, X_val=x[:20], eval_every=2)
    assert first.loss_curve == train_model(x, "ae", 6, 12).loss_curve
    assert first.loss_curve != train_model(x, "ae", 6, 13).loss_curve
    assert len(first.loss_curve) == 6
    assert [step for step, _ in first.val_recon_curve] == [2, 4, 6]
    with torch.no_grad():
        val = torch.tensor(x[:20], dtype=torch.float32)
        _, recon = first.model(val)
        assert first.val_recon_curve[-1][1] == pytest.approx(
            (val - recon).square().mean().item()
        )


def test_angle_head_range_edge():
    from types import SimpleNamespace

    from tgml import models

    head = SimpleNamespace(s=1, phi=0.0)
    pred = models.angle_head(head, np.array([[1.0, -1e-16]]))
    np.testing.assert_array_equal(pred, [0.0])

    below_turn = np.nextafter(2 * np.pi, 0.0)
    angles = np.array([-1e-16, 2 * np.pi, 0.0, below_turn])
    np.testing.assert_array_equal(models.wrap_2pi(angles), [0.0, 0.0, 0.0, below_turn])


def test_sup_learns_ring():
    from tgml.models import angle_head, encode, train_model

    x, theta = population(720, 4840)
    test, held_theta = population(720, 4841)
    center = x.mean(axis=0)
    fit = train_model(
        x - center, "sup", 300, 4840, theta=theta, labeled=np.ones(720, bool)
    )
    codes = encode(fit, test - center)
    assert codes.shape == (720, 2) and codes.dtype == np.float64
    pred = angle_head(fit, codes)
    assert fit.s == 1 and np.all((0 <= pred) & (pred < 2 * np.pi))
    error = np.abs(np.rad2deg(np.angle(np.exp(1j * (pred - held_theta)))))
    # sector_of clamps the angle just below 2π into sector 11 (B2f verifier note).
    sectors = sector_of(held_theta)
    mae = np.mean([error[sectors == j].mean() for j in range(12)])
    print(f"Held-out supervised sector-balanced MAE = {mae:.3f} degrees")
    assert mae < 20


def test_arm_configuration():
    from tgml.models import MODEL_SPECS, model_specs, train_model

    cfg = load_config()
    assert (
        model_specs(cfg)
        == MODEL_SPECS
        == {
            "ae": (0.0, 0.0),
            "grae": (0.1, 0.0),
            "sup": (0.0, 1.0),
            "hybrid": (0.1, 1.0),
        }
    )
    cfg["model"]["arms"]["grae"]["lam_g"] = 1.0
    assert model_specs(cfg)["grae"] == (1.0, 0.0)
    x, _ = population(72, 9)
    for name in ["grae", "sup", "hybrid"]:
        with pytest.raises(ValueError):
            train_model(x, name, 1, 0)


def test_phate_reference_shape():
    from tgml.reference import phate_reference

    x, _ = population(100, 345)
    x -= x.mean(axis=0)
    cfg = load_config()
    y = phate_reference(x, 41, cfg)
    assert y.shape == (len(x), 2) and y.dtype == np.float64
    np.testing.assert_allclose(y.mean(axis=0), 0, atol=1e-12)
    assert np.sqrt((y**2).sum(axis=1).mean()) == pytest.approx(1)
    np.testing.assert_allclose(y, phate_reference(x, 41, cfg), rtol=0, atol=1e-10)


def test_embed_out_of_sample():
    from tgml.reference import embed_out_of_sample

    x = np.array([[0.0, 1.0], [2.0, 1.0], [5.0, 1.0], [5.0, 5.0]])
    y = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 6.0], [-4.0, 2.0]])
    new = np.array([[1.1, 0.9], [5.0, 3.0]])
    np.testing.assert_allclose(
        embed_out_of_sample(x, y, new, 2), [[1.0, 0.0], [-2.0, 4.0]]
    )
