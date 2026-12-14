"""Render raw Cycles frames and publish a separate camera-tracked label pass."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter

# Each worker traces a single CPU thread. Avoid extra BLAS pools competing
# with Cycles, OpenImageDenoise and the independently running 2-D pipeline.
if __name__ == "__main__":
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from video.blender.labels import FONT, draw_labels, labels_for_frame
from video.blender.motion import preview_indices
from video.blender.shots import exposures
from video.timing import FPS, SceneTiming, schedule

CACHE = ROOT / "video/cache/blender"
DATA = CACHE / "data3d.npz"
MAX_WORKERS = 7
SCENES = ("s1_hook", "s6_main", "s9_outlook")
_studio = None
_data = None
_scene = None


def _parse_frames(value: str, total: int) -> range:
    parts = value.split(":")
    if len(parts) != 2:
        raise ValueError("Use a:b for a half-open frame range")
    start = int(parts[0] or "0")
    stop = int(parts[1] or total)
    if not 0 <= start < stop <= total:
        raise ValueError(f"Frame range must be a nonempty subset of 0:{total}")
    return range(start, stop)


def _init_labels(scene):
    global _data, _scene
    with np.load(DATA, allow_pickle=False) as archive:
        _data = dict(archive)
    _scene = scene


def _init(scene, device, samples, height, tmpdir):
    global _studio
    # Blender writes a line for every intermediate exposure via C stdout.
    # Parent progress goes to the terminal. Worker exceptions retain stderr.
    with open(os.devnull, "w") as sink:
        os.dup2(sink.fileno(), 1)
    from video.blender.studio import Studio

    _init_labels(scene)
    _studio = Studio(device, samples, height, tmpdir / f"stage-{os.getpid()}.png")


def _render(frame: int, dest: Path) -> tuple[float, int]:
    start = perf_counter()
    layers = exposures(_scene, frame, _data)
    image = _studio.frame(layers)
    tmp = _studio.tmp.with_name(f"frame-{os.getpid()}.png")
    image.save(tmp, compress_level=2)
    tmp.replace(dest)
    return perf_counter() - start, len(layers)


def _label(frame: int, dest: Path) -> tuple[float, int]:
    start = perf_counter()
    labels = labels_for_frame(_scene, frame, _data)
    tmp = dest.with_suffix(".tmp")
    with Image.open(dest.parent / "raw" / dest.name) as raw:
        draw_labels(raw, labels)
        raw.save(tmp, format="PNG", compress_level=2)
    tmp.replace(dest)
    return perf_counter() - start, len(labels)


def _raw_key(scene_id):
    paths = [DATA, HERE.parent / "style.py", HERE.parent / "timing.py",
             *(HERE / f"{name}.py" for name in ("studio", "geometry", "motion", "shots", "render"))]
    if scene_id == "s9_outlook":
        paths.append(HERE / "outlook.py")
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _key(scene_id):
    digest = hashlib.sha256(_raw_key(scene_id).encode())
    digest.update((HERE / "labels.py").read_bytes())
    if FONT.is_file():
        digest.update(FONT.read_bytes())
    return digest.hexdigest()


def _timing(scene_id: str) -> SceneTiming:
    return next(s for s in schedule() if s.id == scene_id)


def _jobs(scene, args):
    directory = CACHE / scene.id
    if args.preview is not None:
        directory = CACHE / "preview"
        indices = preview_indices(scene.n_frames, args.preview)
        jobs = [(int(i), directory / f"{scene.id}_{k:02d}.png") for k, i in enumerate(indices)]
    else:
        frames = (_parse_frames(args.frames, scene.n_frames) if args.frames
                  else range(scene.n_frames))
        jobs = [(i, directory / f"frame_{i:05d}.png") for i in frames]
    directory.mkdir(parents=True, exist_ok=True)
    return directory, jobs


def _run(scene, args, jobs) -> dict:
    with tempfile.TemporaryDirectory(prefix=scene.id + "-", dir=CACHE) as scratch:
        return _pool(scene, args, jobs, _render, _init,
                     (scene, args.device, args.samples, args.height, Path(scratch)))


def _label_pass(scene, args, jobs) -> dict:
    stats = _pool(scene, args, jobs, _label, _init_labels, (scene,))
    return dict(label_seconds=stats["wall_seconds"], label_workers=stats["workers"],
                label_blocks=stats["exposures"], labelled_utc=stats["finished_utc"])


def _pool(scene, args, jobs, work, init, initargs) -> dict:
    workers = min(args.workers, len(jobs))
    start = perf_counter()
    mode = "labels" if work is _label else f"Cycles {args.device} {args.samples} spp"
    print(f"{scene.id} {scene.key} | {len(jobs)} frames | {workers} workers | "
          f"{args.height}p, {mode}", flush=True)
    seconds = 0
    renders = 0
    with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
            initializer=init, initargs=initargs) as pool:
        futures = {pool.submit(work, frame, dest): frame for frame, dest in jobs}
        for done, future in enumerate(as_completed(futures), 1):
            try:
                duration, n_layers = future.result()
            except BaseException:
                for pending in futures:
                    pending.cancel()
                print(f"{scene.id} failed at frame {futures[future]}", file=sys.stderr)
                raise
            seconds += duration
            renders += n_layers
            if done in (1, len(jobs)) or done % 100 == 0:
                elapsed = perf_counter() - start
                print(f"{scene.id} {done}/{len(jobs)} in {elapsed:.1f}s "
                      f"({done / elapsed:.2f} fps, {seconds / done:.3f}s/worker frame)",
                      flush=True)
    elapsed = perf_counter() - start
    return dict(workers=workers, exposures=renders, wall_seconds=round(elapsed, 3),
                mean_worker_seconds=round(seconds / len(jobs), 4),
                seconds_per_frame=round(elapsed / len(jobs), 4),
                finished_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))


def _current(marker: Path, info: dict, jobs: list) -> bool:
    if not marker.is_file():
        return False
    old = json.loads(marker.read_text())
    return (old.get("complete") and info.items() <= old.items()
            and len(list(marker.parent.glob("*.png"))) == len(jobs)
            and all(path.is_file() and path.stat().st_size for _, path in jobs))


def _publish(marker: Path, info: dict, jobs: list) -> None:
    expected = {path for _, path in jobs}
    for stale in marker.parent.glob("frame_*.png"):
        if stale not in expected and stale.stem.removeprefix("frame_").isdigit():
            stale.unlink()
    if set(marker.parent.glob("*.png")) != expected or not all(p.stat().st_size for p in expected):
        raise RuntimeError("Frame set incomplete or unexpected PNG found")
    tmp = marker.with_suffix(".tmp")
    tmp.write_text(json.dumps({**info, "complete": True}, indent=2) + "\n")
    tmp.replace(marker)


def main() -> None:
    """Validate scene settings and publish a completion marker only for a full run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENES, required=True)
    parser.add_argument("--device", choices=("CPU", "GPU"), default="CPU")
    parser.add_argument("--workers", type=int, choices=range(1, MAX_WORKERS + 1))
    parser.add_argument("--height", type=int, choices=(720, 900, 1080), default=1080)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--force", action="store_true", help="Rebuild an already complete scene")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--labels-only", action="store_true",
                      help="Reapply annotations to complete current raw frames, without Blender")
    mode.add_argument("--preview", type=int, metavar="N", help="N evenly spaced previews")
    mode.add_argument("--frames", metavar="A:B", help="Only frames A through B-1 (no partial meta)")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    if args.workers is None:
        args.workers = 1 if args.device == "GPU" else MAX_WORKERS
    if not DATA.is_file():
        parser.error("Run .venv/bin/python video/blender/make_data3d.py first")
    scene = _timing(args.scene)
    try:
        directory, jobs = _jobs(scene, args)
    except ValueError as exc:
        parser.error(str(exc))
    full = args.preview is None and args.frames is None
    meta = directory / "meta.json"
    raw = directory / "raw"
    raw.mkdir(exist_ok=True)
    raw_meta = raw / "meta.json"
    raw_jobs = [(i, raw / dest.name) for i, dest in jobs]
    settings = dict(n_frames=scene.n_frames, fps=FPS, timing_key=scene.key,
                    width=args.height * 16 // 9, height=args.height, device=args.device,
                    samples=args.samples, rendered_every=1, raw_key=_raw_key(scene.id),
                    engine="CYCLES", denoiser="OPENIMAGEDENOISE")
    labelled = dict(**settings, labels=True, render_key=_key(scene.id))
    reuse = full and _current(raw_meta, settings, raw_jobs)
    if args.labels_only and not reuse:
        parser.error("Missing, incomplete or stale raw frames. Rebuild the scene first.")
    if reuse and not args.force and not args.labels_only and _current(meta, labelled, jobs):
        print(f"{scene.id} current ({len(jobs)} frames, {scene.key})")
        return
    if args.preview is None:
        meta.unlink(missing_ok=True)
    if reuse and (args.labels_only or not args.force):
        raw_info = json.loads(raw_meta.read_text())
        print(f"{scene.id} reusing {len(jobs)} raw frames", flush=True)
    else:
        raw_meta.unlink(missing_ok=True)
        raw_info = {**settings, **_run(scene, args, raw_jobs)}
        print(json.dumps(raw_info), flush=True)
        if full:
            if scene.key != _timing(scene.id).key or settings["raw_key"] != _raw_key(scene.id):
                raise RuntimeError("Scene inputs changed during render. Please rerun this scene.")
            _publish(raw_meta, raw_info, raw_jobs)
    stats = _label_pass(scene, args, jobs)
    print(json.dumps(stats), flush=True)
    if full:
        if scene.key != _timing(scene.id).key or labelled["render_key"] != _key(scene.id):
            raise RuntimeError("Scene inputs changed during labelling. Please rerun this scene.")
        _publish(meta, {**raw_info, **labelled, **stats}, jobs)


if __name__ == "__main__":
    main()
