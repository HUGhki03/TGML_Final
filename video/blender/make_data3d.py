"""Export the held-out points and X2 curve nodes with the project's Python."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

import numpy as np
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments import common, h2_models_by_readouts as h2, x2_curvature as x2
from slides.animations import _first_clip
from tgml.decoders import harmonics
from tgml.surrogate import preferred_directions
from video.blender.motion import arc_map

CACHE = ROOT / "video/cache/blender"
FULL = ROOT / "results/full"


def _hook(ctx: common.Context) -> dict:
    seed = common.seed_for(ctx, 0, 0)
    d = common.prepare(ctx, ctx.folds[0], "natural", seed)
    width = ctx.cfg["data"]["bin_s"]
    clip = _first_clip(d.t_test, width, round(20 / width))
    raw = ctx.session.counts[:, ctx.session.unit_group == "adn"]
    # prepare already fits the square-root-count centering on these 720
    # training windows. Only the visual colour and tuning use head angle.
    pca = PCA(n_components=3, svd_solver="full", random_state=seed).fit(d.X_train)
    return dict(
        seed=seed, bin_s=width, train_idx=d.train_idx, test_idx=d.test_idx,
        test_time=d.t_test, pca=pca.transform(d.X_test), pca_theta=d.theta_test,
        clip_idx=np.arange(len(d.t_test))[clip], clip_counts=raw[d.test_idx[clip]],
        preferred=preferred_directions(raw[d.train_idx], d.theta_train),
    )


def _codes(ctx: common.Context, fold: int) -> dict:
    n_sectors = ctx.cfg["splits"]["n_sectors"]
    with np.load(FULL / "h2_predictions.npz", allow_pickle=False) as archive:
        # H2._surrogate_data changes only X, leaving the entire held-out
        # clock and theta shared. X2 checks session indices before fitting.
        theta, keep = x2._held_out(ctx, archive, fold)
        out = dict(figure_fold=fold, code_theta=theta,
                   arc_test_idx=archive[f"f{fold}_arc_test_idx"])
        for name in ("grae", "surrogate_grae"):
            z = archive[f"f{fold}_s0_natural_{name}_code"]
            if z.shape != (len(theta), 2) or not np.isfinite(z).all():
                raise ValueError(f"Invalid held-out {name} code")
            _, (_, coefs, g) = x2._measure(z, theta, keep, h2.ARC_HARMONICS, n_sectors)
            grid = g["theta_grid"]
            curve = harmonics(grid, h2.ARC_HARMONICS) @ coefs
            angles, circle = arc_map(g["speed"], n_sectors)
            step = angles[::len(grid) // n_sectors]
            shares = np.diff(np.r_[step, step[0] + 2 * np.pi]) / (2 * np.pi)
            np.testing.assert_allclose(shares, g["arc_share"], atol=1e-12, rtol=0)
            out["theta_grid"] = grid
            for key, value in dict(code=z, coefs=coefs, curve=curve, circle=circle,
                                   angles=angles, arc_share=g["arc_share"]).items():
                out[f"{name}_{key}"] = value
    return out


def main() -> None:
    """Write the two scenes' inputs to an atomic, pickle-free NPZ cache."""
    numbers = (FULL / "numbers.tex").read_text()
    matches = re.findall(r"\\@namedef\{rv@h2_table2-figure_fold\}\{(\d+)\}", numbers)
    if len(matches) != 1:
        raise ValueError("Expected one h2_table2-figure_fold macro in numbers.tex")
    fold = int(matches[0])
    CACHE.mkdir(parents=True, exist_ok=True)
    ctx = common.setup(argparse.Namespace(
        config=ROOT / "configs/frozen.yaml", smoke=False, folds=sorted({0, fold}),
        out=CACHE, figdir=CACHE, n_jobs=1))
    data = {**_hook(ctx), **_codes(ctx, fold)}
    tmp = CACHE / "data3d.tmp.npz"
    np.savez(tmp, **data)
    tmp.replace(CACHE / "data3d.npz")
    print(f"Hook fold 0, seed {data['seed']}: {len(data['train_idx'])} train, "
          f"{len(data['pca'])} PC points, clip {data['clip_counts'].shape}")
    print(f"Figure fold {fold}: {len(data['code_theta'])} points per code, "
          f"{len(data['arc_test_idx'])} arc rows, {len(data['theta_grid'])} nodes")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
