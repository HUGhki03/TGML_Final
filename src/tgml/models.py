"""Full-batch autoencoders with PHATE geometry and circular supervision."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from tgml.config import load_config


def model_specs(cfg: dict) -> dict[str, tuple[float, float]]:
    """Return (geometry, supervision) loss coefficients for each configured arm."""
    return {
        name: (float(arm["lam_g"]), float(arm["lam_s"]))
        for name, arm in cfg["model"]["arms"].items()
    }


_CONFIG = load_config()
MODEL_SPECS: dict[str, tuple[float, float]] = model_specs(_CONFIG)


class AE(nn.Module):
    """Symmetric MLP autoencoder with linear latent and output layers."""

    def __init__(
        self, n_in: int, hidden: tuple[int, ...] = (64, 32), latent: int = 2
    ) -> None:
        super().__init__()
        widths = (n_in, *hidden, latent)
        self.encoder = self._mlp(widths)
        self.decoder = self._mlp(widths[::-1])

    @staticmethod
    def _mlp(widths: tuple[int, ...]) -> nn.Sequential:
        layers = []
        for i, (n_in, n_out) in enumerate(zip(widths, widths[1:])):
            if i:
                layers.append(nn.ReLU())
            layers.append(nn.Linear(n_in, n_out, device="cpu", dtype=torch.float32))
        return nn.Sequential(*layers)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Return (n, latent) codes and (n, n_in) reconstructions for x."""
        z = self.encoder(x)
        return z, self.decoder(z)


def hybrid_loss(
    x: Tensor,
    x_hat: Tensor,
    z: Tensor,
    y_ref: Tensor | None,
    theta: Tensor | None,
    labeled: Tensor | None,
    s: int,
    phi: Tensor,
    lam_g: float = 0.1,
    lam_s: float = 1.0,
    r_min: float = 0.05,
    weight: Tensor | None = None,
) -> Tensor:
    """Compute full-batch reconstruction, geometry, and circular losses.

    Parameters
    ----------
    x, x_hat : (B, p) tensors
        Input features and reconstruction.
    z, y_ref : (B, 2) tensors
        Learned code and fixed geometry target.
    theta, labeled : (B,) tensors
        Measured angles in radians and boolean supervision mask.
    s, phi : int, scalar tensor
        Fixed orientation sign and learned offset in radians.
    lam_g, lam_s, r_min : float
        Geometry and supervision coefficients and floor on the latent norm.
    weight : (B,) tensor, optional
        Non-negative supervision weights with positive total on labeled rows.
    """
    loss = F.mse_loss(x_hat, x)
    if lam_g > 0:
        if y_ref is None:
            raise ValueError("Geometry loss requires y_ref")
        loss = loss + lam_g * F.mse_loss(z, y_ref)
    if lam_s > 0:
        if theta is None or labeled is None or labeled.dtype != torch.bool:
            raise ValueError("Supervision requires theta and a boolean labeled mask")
        if labeled.any():
            zl = z[labeled]
            u = zl / zl.norm(dim=1, keepdim=True).clamp_min(r_min)
            t = s * (theta[labeled] - phi)
            cos_err = u[:, 0] * torch.cos(t) + u[:, 1] * torch.sin(t)
            errors = 1 - cos_err
            if weight is None:
                supervised = errors.mean()
            else:
                if weight.shape != labeled.shape:
                    raise ValueError("weight must have one entry per window")
                w = weight[labeled]
                total = w.sum()
                if (w < 0).any() or not torch.isfinite(total) or total <= 0:
                    raise ValueError(
                        "Labeled weights must be non-negative with positive finite sum"
                    )
                supervised = (w * errors).sum() / total
            loss = loss + lam_s * supervised
    return loss


def orientation_from_reference(
    y_ref: np.ndarray, theta: np.ndarray, labeled: np.ndarray
) -> tuple[int, float]:
    """Align (n, 2) reference codes to (n,) angles in radians on labeled rows.

    Returns
    -------
    int, float
        Orientation (+1 on ties) and optimal circular offset in radians.
    """
    y = y_ref[labeled]
    angles = np.arctan2(y[:, 1], y[:, 0])
    targets = theta[labeled]
    # Maximizing over the offset leaves the magnitude of each circular sum.
    signs = (1, -1)
    resultants = [np.exp(1j * (targets - s * angles)).sum() for s in signs]
    best = int(np.argmax(np.abs(resultants)))
    return signs[best], float(np.angle(resultants[best]))


@dataclass
class Trained:
    """Fitted encoder, circular head, training history, and elapsed seconds."""

    name: str
    model: AE
    s: int
    phi: float
    lam_g: float
    lam_s: float
    loss_curve: list[float]
    val_recon_curve: list[tuple[int, float]]
    seconds: float


def _float_tensor(values: np.ndarray) -> Tensor:
    return torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32))


def train_model(
    X: np.ndarray,
    name: str,
    steps: int,
    seed: int,
    y_ref: np.ndarray | None = None,
    theta: np.ndarray | None = None,
    labeled: np.ndarray | None = None,
    lr: float = 1e-3,
    lam_g: float | None = None,
    lam_s: float | None = None,
    X_val: np.ndarray | None = None,
    eval_every: int = 50,
    r_min: float = 0.05,
    sup_weight: np.ndarray | None = None,
) -> Trained:
    """Fit an arm by full-batch Adam on (n, p) training features.

    Parameters
    ----------
    X, X_val : (n, p), (m, p) arrays
        Training and optional validation features centered on training means.
    name, steps, seed : str, int, int
        Configured arm, number of optimizer updates, initialization seed.
    y_ref : (n, 2) array, optional
        Fixed training reference for geometry loss or hybrid orientation.
    theta, labeled, sup_weight : (n,) arrays, optional
        Radians, boolean supervision mask, and optional supervision weights.
    lr, lam_g, lam_s, r_min : float
        Adam learning rate, optional loss coefficients, and latent norm floor.
    eval_every : int
        Log validation reconstruction MSE after each multiple of this step.
    """
    start = perf_counter()
    default_g, default_s = MODEL_SPECS[name]
    lam_g = default_g if lam_g is None else lam_g
    lam_s = default_s if lam_s is None else lam_s
    x = _float_tensor(X)
    val = _float_tensor(X_val) if X_val is not None else None
    if lam_g < 0 or lam_s < 0 or r_min <= 0:
        raise ValueError("Loss coefficients must be non-negative and r_min positive")
    if steps < 0 or (val is not None and eval_every <= 0):
        raise ValueError(
            "steps must be non-negative and eval_every positive for validation"
        )

    ref = angles = mask = weights = None
    if lam_g > 0 or (name == "hybrid" and lam_s > 0):
        if y_ref is None or y_ref.shape != (len(x), 2):
            raise ValueError(
                "Geometry or hybrid orientation requires y_ref of shape (n, 2)"
            )
        ref = _float_tensor(y_ref)
    s, phi0 = 1, 0.0
    if lam_s > 0:
        if theta is None or labeled is None:
            raise ValueError("Supervision requires theta and labeled")
        if (
            theta.shape != (len(x),)
            or labeled.shape != theta.shape
            or labeled.dtype != bool
        ):
            raise ValueError("Expected (n,) angles and a matching boolean labeled mask")
        if name == "hybrid":
            s, phi0 = orientation_from_reference(y_ref, theta, labeled)
        angles = _float_tensor(theta)
        mask = torch.from_numpy(np.ascontiguousarray(labeled))
        if sup_weight is not None:
            weights = _float_tensor(sup_weight)

    torch.manual_seed(seed)
    cfg = _CONFIG["model"]
    model = AE(x.shape[1], tuple(cfg["hidden"]), cfg["latent"])
    phi = torch.tensor(phi0, dtype=x.dtype, device=x.device, requires_grad=lam_s > 0)
    params = list(model.parameters())
    if lam_s > 0:
        params.append(phi)
    optimizer = torch.optim.Adam(params, lr=lr)
    curve: list[float] = []
    validation: list[tuple[int, float]] = []
    for step in range(1, steps + 1):
        optimizer.zero_grad()
        z, x_hat = model(x)
        loss = hybrid_loss(
            x, x_hat, z, ref, angles, mask, s, phi, lam_g, lam_s, r_min, weights
        )
        loss.backward()
        optimizer.step()
        curve.append(loss.item())
        if val is not None and step % eval_every == 0:
            with torch.no_grad():
                _, recon = model(val)
                validation.append((step, F.mse_loss(recon, val).item()))
    model.eval()
    return Trained(
        name,
        model,
        s,
        phi.item(),
        lam_g,
        lam_s,
        curve,
        validation,
        perf_counter() - start,
    )


@torch.no_grad()
def encode(tr: Trained, X: np.ndarray) -> np.ndarray:
    """Return (n, 2) float64 codes for (n, p) inputs in training coordinates."""
    return tr.model.encoder(_float_tensor(X)).numpy().astype(np.float64)


def wrap_2pi(a: np.ndarray) -> np.ndarray:
    """Wrap angles in radians to [0, 2π), preserving the input shape."""
    period = 2 * np.pi
    wrapped = np.remainder(a, period)
    # A tiny negative angle can round to the period during the remainder.
    return np.where(wrapped >= period, 0.0, wrapped)


def angle_head(tr: Trained, z: np.ndarray) -> np.ndarray:
    """Map (n, 2) codes to (n,) predicted angles in radians within [0, 2π)."""
    return wrap_2pi(tr.s * np.arctan2(z[:, 1], z[:, 0]) + tr.phi)
