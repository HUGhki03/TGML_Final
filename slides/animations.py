"""Render the three fold-zero animations used in the project video."""

import argparse
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits
import torch

from experiments import common, h4_titration
from tgml.config import load_config
from tgml.metrics import circ_err_deg
from tgml.models import AE, Trained, angle_head, encode


def _snapshots(fit: Callable[[], Trained], x_test: np.ndarray,
               steps: int) -> dict[int, np.ndarray]:
    # Observe the encoder just before the next update. Validation forwards
    # have gradients disabled and must not advance the snapshot clock.
    frames = {}
    step = 0
    x = torch.from_numpy(np.ascontiguousarray(x_test, dtype=np.float32))

    def observe(module, args):
        nonlocal step
        if isinstance(module, AE) and torch.is_grad_enabled():
            if step % 25 == 0:
                with torch.no_grad():
                    frames[step] = module.encoder(x).numpy().astype(float)
            step += 1

    with torch.nn.modules.module.register_module_forward_pre_hook(observe):
        trained = fit()
    if step != steps:
        raise RuntimeError(f"Observed {step} training forwards for {steps} updates")
    frames[steps] = encode(trained, x_test)
    return frames


def _first_clip(t: np.ndarray, width: float, count: int) -> slice:
    gaps = np.flatnonzero(~np.isclose(np.diff(t), width, rtol=0, atol=1e-7)) + 1
    edges = np.r_[0, gaps, len(t)]
    for start, stop in zip(edges[:-1], edges[1:]):
        if stop - start >= count:
            return slice(start, start + count)
    raise ValueError(f"No tracking stretch contains {count} consecutive windows")


def _save(fig: Figure, path: Path, count: int, duration: int,
          draw: Callable[[int], None]) -> None:
    canvas = FigureCanvasAgg(fig)
    frames = []
    for i in range(count):
        draw(i)
        canvas.draw()
        frames.append(Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB")
                      .quantize(colors=256))
    frames[0].save(path, save_all=True, append_images=frames[1:],
                   duration=duration, loop=0, optimize=False)
    with Image.open(path) as gif:
        if gif.n_frames != count or path.stat().st_size > 8_000_000:
            raise ValueError(f"Unexpected GIF frame count or size: {path}")
        gif.seek(count - 1)
        gif.convert("RGB").save(path.with_suffix(".png"))


def _scatter_movie(path, codes, angles, titles, captions, duration):
    # Keep each panel's scale fixed over time; the decoy panels share codes.
    fig = Figure(figsize=(8.6, 4.5), dpi=100)
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.08, right=.88, bottom=.15, top=.81, wspace=.33)
    dots = []
    for ax, series, theta in zip(axes, codes, angles, strict=True):
        all_codes = np.concatenate(series)
        lo, hi = all_codes.min(axis=0), all_codes.max(axis=0)
        center, radius = (lo + hi) / 2, .54 * max(hi - lo)
        ax.set(xlim=center[0] + radius * np.array([-1, 1]),
               ylim=center[1] + radius * np.array([-1, 1]), aspect="equal",
               xlabel="Code dimension 1 (a.u.)", ylabel="Code dimension 2 (a.u.)")
        dots.append(ax.scatter(*series[0].T, c=np.degrees(theta) % 360,
                               s=6, linewidths=0, cmap="twilight", vmin=0, vmax=360))
    bar = fig.colorbar(dots[0], cax=fig.add_axes([.91, .20, .017, .51]),
                       ticks=[0, 90, 180, 270, 360])
    bar.ax.set_title("Angle (°)", fontsize=10)
    heading = fig.suptitle(captions[0], fontsize=16)

    def draw(i):
        heading.set_text(captions[i])
        for ax, dot, series, labels in zip(axes, dots, codes, titles, strict=True):
            dot.set_offsets(series[i])
            ax.set_title(labels[i])

    _save(fig, path, len(captions), duration, draw)


def _compass(path, data, hybrid, width):
    clip = _first_clip(data.t_test, width, round(20 / width))
    theta = data.theta_test[clip]
    pred = angle_head(hybrid, encode(hybrid, data.X_test[clip]))
    errors = circ_err_deg(pred, theta)
    fig = Figure(figsize=(5.6, 4.8), dpi=100)
    ax = fig.add_subplot(projection="polar")
    fig.subplots_adjust(top=.80, bottom=.19)
    fig.suptitle("Head direction during 20 s of wake", fontsize=16)
    ax.set(ylim=(0, 1), yticks=[])
    needles = [ax.plot([], [], color=color, lw=3, label=label)[0]
               for color, label in [("black", "Tracked"), ("#D55E00", "Hybrid")]]
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2, frameon=False)
    status = fig.text(.5, .88, "", ha="center")

    def draw(i):
        for needle, angle, length in zip(needles, (theta[i], pred[i]), (.98, .78)):
            needle.set_data([angle, angle], [0, length])
        status.set_text(f"{i * width:.1f} s     Absolute error {errors[i]:.1f}°")

    _save(fig, path, len(theta), round(1000 * width), draw)


def _decoy(ctx, seed, out):
    # The video always includes the full dose sequence, even at smoke steps.
    sizes = load_config()["nuisance"]["decoy_k"]
    cfg = dict(ctx.cfg, nuisance=dict(ctx.cfg["nuisance"], decoy_k=sizes))
    extra, lag, plans, _ = h4_titration._interventions(replace(ctx, cfg=cfg))
    plan = plans[0]
    shared = common.prepare(ctx, plan.fold, "natural", seed, extra_counts=extra)
    mask = np.ones(len(shared.train_idx), dtype=bool)
    codes = []
    for name in ["baseline", *(f"decoy_{k}" for k in sizes)]:
        cols = plan.columns[name]
        data = replace(shared, X_train=shared.X_train.take(cols, axis=1),
                       X_val=shared.X_val.take(cols, axis=1),
                       X_test=shared.X_test.take(cols, axis=1))
        fit = common.fit_arms(ctx, data, ["grae"], mask, seed)["grae"]
        codes.append(encode(fit, data.X_test))
    # Use the same points on both sides where the lagged angle was observed.
    delayed = lag[shared.test_idx]
    valid = np.isfinite(delayed)
    paired = [z[valid] for z in codes]
    _scatter_movie(out / "decoy_switch.gif", [paired, paired],
                   [shared.theta_test[valid], delayed[valid]],
                   [["Tracked head angle"] * len(codes), ["60 s shifted angle"] * len(codes)],
                   [f"decoy units k = {k}" for k in [0, *sizes]], 1500)


def main() -> None:
    """Write held-out code, compass and decoy movies and their final stills."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    start = perf_counter()
    ctx = common.setup(argparse.Namespace(smoke=args.smoke, config=Path("configs/frozen.yaml"),
                                          folds=[0], out=None, figdir=None, n_jobs=1))
    out = ctx.figdir / "anim"
    out.mkdir(exist_ok=True)
    seed = common.seed_for(ctx, 0, 0)
    data = common.prepare(ctx, ctx.folds[0], "natural", seed)
    ref = common.fit_reference(ctx, data, seed)
    mask = np.ones(len(data.train_idx), dtype=bool)
    steps = ctx.cfg["model"]["steps"]

    def fit(arm):
        return common.fit_arms(ctx, data, [arm], mask, seed, y_ref=ref)[arm]

    series = [_snapshots(lambda: fit(arm), data.X_test, steps) for arm in ("ae", "grae")]
    ticks = list(series[0])
    _scatter_movie(out / "codes_training.gif", [list(s.values()) for s in series],
                   [data.theta_test] * 2,
                   [[f"{name}, step {n}" for n in ticks] for name in ("AE", "GRAE")],
                   ["Held-out codes during training"] * len(ticks), 250)
    _compass(out / "compass.gif", data, fit("hybrid"), ctx.cfg["data"]["bin_s"])
    _decoy(ctx, seed, out)
    print(f"Wrote animations to {out} in {perf_counter() - start:.1f} s")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
