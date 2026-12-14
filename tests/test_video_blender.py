"""Blender geometry, label placement, provenance and frame contract."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tgml.curvature import fourier_curve_geometry
from tgml.decoders import harmonics
from video import style
from video.blender.motion import (
    TAU, arc_map, hook_cues, main_cues, preview_indices, sample_clip, unit_xy,
)
from video.timing import FPS, Caption, SceneTiming, schedule

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "video/cache/blender"
PREDICTIONS = ROOT / "results/full/h2_predictions.npz"


@pytest.mark.parametrize("radius", [0.25, 1, 13.7])
def test_circle_maps_to_itself(radius):
    theta = TAU * np.arange(4320) / 4320
    angles, dest = arc_map(np.full(len(theta), radius))
    np.testing.assert_allclose(dest, radius * unit_xy(theta), atol=2e-11)
    np.testing.assert_allclose(angles[::360], TAU * np.arange(12) / 12, atol=1e-12)


def test_nonuniform_speed_includes_last_cell_and_aligns_by_circular_loss():
    grid = TAU * np.arange(120) / 120
    speed = 2 + np.sin(grid + 0.2) + 0.4 * np.cos(3 * grid)
    angles, dest = arc_map(speed)
    steps = np.diff(np.r_[angles, angles[0] + TAU])
    assert np.all(steps > 0)
    np.testing.assert_allclose(steps / TAU, (speed + np.roll(speed, -1)) / (2 * speed.sum()))
    np.testing.assert_allclose(np.linalg.norm(dest, axis=1), speed.mean())
    assert abs(np.sin(grid[::10] - angles[::10]).sum()) < 1e-10
    assert np.cos(grid[::10] - angles[::10]).sum() > 0


@pytest.mark.parametrize("speed", [np.ones(13), np.zeros(24), np.array([np.nan] * 12)])
def test_invalid_arc_grid(speed):
    with pytest.raises(ValueError):
        arc_map(speed)


def _timeline(starts):
    origin = 123.0  # local seconds must not depend on the preceding scenes
    captions = tuple(Caption(i, "test", origin + t, origin + t + 1.5, "")
                     for i, t in enumerate(starts))
    return SceneTiming("test", "", "", origin, origin + starts[-1] + 3, captions)


@pytest.mark.parametrize("offset", [0, 6])
def test_events_follow_caption_clock_including_pauses(offset):
    s = _timeline(np.array([2, 7, 12, 16, 25, 32, 44]) + offset)

    def at(t):
        return main_cues(s, (t + offset) * FPS)

    assert at(11).sweep == 0 and at(14).sweep == pytest.approx(0.5)
    assert at(16).sweep == 1 and at(16).beads == 0
    assert at(18).beads == 1 and at(18).straight == 0
    assert 0 < at(21).straight < 1
    assert at(25).straight == at(25).errors == 1
    assert at(32).swap == 0 and at(38).swap == 1
    assert at(38).sym_straight == 0 and at(44).sym_straight == 1
    assert at(44).sym_errors == 1
    assert hook_cues(s, 0).cloud == 1
    assert hook_cues(s, (6 + offset) * FPS).arena == 1
    assert hook_cues(s, (7 + offset) * FPS).units == 0
    assert hook_cues(s, (10 + offset) * FPS).units == 1
    assert hook_cues(s, (12 + offset) * FPS).cloud == 0
    assert hook_cues(s, (15 + offset) * FPS).cloud == 1


def test_clip_moves_on_short_arc_and_keeps_raw_samples():
    clip = dict(clip_idx=np.array([1, 2]), bin_s=0.2,
                pca_theta=np.radians([108, 350, 10]), pca=np.arange(9).reshape(3, 3),
                clip_counts=np.array([[1, 2], [0, 4]]))
    theta, count, point = sample_clip(clip, np.array([0, 0.1, 0.2, 0.3, 0.4]))
    np.testing.assert_allclose(unit_xy(theta), unit_xy(np.radians([350, 0, 10, 0, 350])),
                               atol=1e-12)
    np.testing.assert_allclose(point[[0, 2, 4]], clip["pca"][[1, 2, 1]])
    np.testing.assert_allclose(point[1], [4.5, 5.5, 6.5])
    np.testing.assert_allclose(count[[0, 2]], clip["clip_counts"])


def test_preview_spans_scene_including_last_frame():
    frames = preview_indices(734, 24)
    assert len(frames) == 24 and frames[0] == 0 and frames[-1] == 733
    assert np.ptp(np.diff(frames)) <= 1


def test_review_rejects_paint_outside_stage_and_type_over_points():
    from video.blender.labels import Label
    from video.blender.review import check_frame

    box = (300, 800, 610, 837)
    raw = Image.new("RGB", (1920, 1080), style.BACKGROUND)
    raw.paste(style.ACCENT, (300, 200, 810, 550))
    painted = raw.copy()
    painted.paste(style.TEXT_DIM, box)
    label = Label("test", (455, 500), box, 38, style.TEXT_DIM, 1., False)
    check_frame(painted, raw, [label])
    with pytest.raises(ValueError, match="missing"):
        check_frame(raw, raw, [label])
    with pytest.raises(ValueError, match="collision"):
        check_frame(painted, raw, [label, label])
    with pytest.raises(ValueError, match="geometry"):
        check_frame(painted, raw, [replace(label, box=(300, 210, 610, 245))])
    for point in [(320, 124), (1540, 422), (515, 1023)]:
        spill = painted.copy()
        spill.putpixel(point, (128, 128, 128))
        with pytest.raises(ValueError, match="outside"):
            check_frame(spill, raw, [label])


def test_partial_ranges_are_local_and_fail_closed():
    from video.blender.render import _parse_frames

    assert list(_parse_frames("2:5", 6)) == [2, 3, 4]
    assert list(_parse_frames("5:", 6)) == [5]
    for bad in ("0:7", "4:4", "5:3", "0:2:3", "2", "-1:3"):
        with pytest.raises(ValueError):
            _parse_frames(bad, 6)


def test_cache_publication_previews_and_partial_renders(tmp_path, monkeypatch):
    """Exercise the CLI bookkeeping in isolation from real-frame consumers."""
    import sys
    from video.blender import render

    t = replace(_timeline([0]), id="s1_hook", end=123 + 4 / FPS)
    marker = tmp_path / t.id / "meta.json"
    data = tmp_path / "data3d.npz"
    np.savez(data, inputs=np.arange(3))
    monkeypatch.setattr(render, "CACHE", tmp_path)
    monkeypatch.setattr(render, "DATA", data)
    monkeypatch.setattr(render, "_timing", lambda _: t)
    calls = []
    label_calls = []

    def fake_run(scene, args, jobs):
        assert marker.exists() == (args.preview is not None)
        calls.append([i for i, _ in jobs])
        for _, dest in jobs:
            Image.new("RGB", (1280, 720), style.BACKGROUND).save(dest)
        return {}

    def fake_labels(scene, args, jobs):
        assert marker.exists() == (args.preview is not None)
        label_calls.append([i for i, _ in jobs])
        for _, dest in jobs:
            raw = dest.parent / "raw" / dest.name
            with Image.open(raw) as im:
                assert im.getpixel((100, 200)) == (11, 15, 23)
                im.putpixel((100, 200), (255, 255, 255))
                im.save(dest)
        return {}

    def invoke(*flags):
        monkeypatch.setattr(sys, "argv", ["render.py", "--scene", t.id, "--height", "720", *flags])
        render.main()

    monkeypatch.setattr(render, "_run", fake_run)
    monkeypatch.setattr(render, "_label_pass", fake_labels)
    invoke()
    assert json.loads(marker.read_text())["timing_key"] == t.key
    assert json.loads(marker.read_text())["labels"] is True
    invoke()
    assert calls == [[0, 1, 2, 3]]
    assert label_calls == calls
    invoke("--labels-only")
    assert len(calls) == 1 and len(label_calls) == 2
    with monkeypatch.context() as patch:
        patch.setattr(render, "_key", lambda _: "changed-lettering")
        invoke()
        assert len(calls) == 1 and len(label_calls) == 3
        assert json.loads(marker.read_text())["render_key"] == "changed-lettering"

        def fail(*args):
            raise RuntimeError("interrupted labelling")

        patch.setattr(render, "_label_pass", fail)
        with pytest.raises(RuntimeError, match="interrupted"):
            invoke("--labels-only")
        assert not marker.exists() and (marker.parent / "raw/meta.json").is_file()
    invoke()
    assert marker.exists() and len(calls) == 1 and len(label_calls) == 4
    invoke("--preview", "2")
    assert calls[-1] == [0, 3] and marker.exists()
    invoke("--frames", "1:3")
    assert calls[-1] == [1, 2] and not marker.exists()
    with pytest.raises(SystemExit):
        invoke("--labels-only")
    invoke()
    assert marker.exists()
    # An audio edit at fixed total duration still requires fresh footage.
    t = replace(t, captions=(replace(t.captions[0], end=t.start + 0.1),))
    with pytest.raises(SystemExit):
        invoke("--labels-only")
    invoke()
    assert len(calls) == 5 and json.loads(marker.read_text())["timing_key"] == t.key
    (marker.parent / "raw/frame_00001.png").unlink()
    with pytest.raises(SystemExit):
        invoke("--labels-only")
    assert len(calls) == 5


@pytest.fixture
def data():
    if not (CACHE / "data3d.npz").is_file():
        pytest.skip("Run video/blender/make_data3d.py for the real-data checks")
    with np.load(CACHE / "data3d.npz", allow_pickle=False) as archive:
        yield archive


@pytest.mark.parametrize("name", ["grae", "surrogate_grae"])
def test_beads_match_project_geometry_and_raw_points(data, name):
    coef = data[name + "_coefs"]
    geom = fourier_curve_geometry(coef, n_grid=len(data["theta_grid"]))
    theta = geom["theta_grid"]
    stride = len(theta) // 12
    np.testing.assert_allclose(data[name + "_curve"], harmonics(theta, len(coef) // 2) @ coef)
    circle = data[name + "_circle"]
    beads = circle[::stride]
    angles = np.unwrap(np.arctan2(beads[:, 1], beads[:, 0]))
    steps = np.diff(np.r_[angles, angles[0] + TAU])
    assert np.all(steps > 0)
    np.testing.assert_allclose(steps / TAU, geom["arc_share"], atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(circle, axis=1) * TAU, geom["length"])
    if not PREDICTIONS.is_file():
        pytest.skip("H2 predictions are a regenerable output")
    fold = int(data["figure_fold"])
    with np.load(PREDICTIONS) as h2:
        prefix = f"f{fold}_"
        raw = h2[prefix + "s0_natural_" + name + "_code"]
        np.testing.assert_array_equal(data[name + "_code"], raw)
        np.testing.assert_array_equal(data["code_theta"], h2[prefix + "theta"])
        keep = np.isin(h2[prefix + "test_idx"], h2[prefix + "arc_test_idx"])
        design = harmonics(data["code_theta"][keep], len(coef) // 2)
        np.testing.assert_allclose(coef, np.linalg.lstsq(design, raw[keep], rcond=None)[0])


def test_held_out_clip_and_training_only_pca(data):
    assert data["pca"].shape == (len(data["pca_theta"]), 3)
    assert data["clip_counts"].shape == (100, 31)
    assert data["preferred"].shape == (31,)
    assert not np.intersect1d(data["train_idx"], data["test_idx"]).size
    assert len(data["train_idx"]) == 720
    np.testing.assert_allclose(np.diff(data["test_time"][data["clip_idx"]]), 0.2)
    if PREDICTIONS.is_file():
        with np.load(PREDICTIONS) as h2:
            np.testing.assert_array_equal(data["train_idx"], h2["f0_s0_natural_train_idx"])
            np.testing.assert_array_equal(data["test_idx"], h2["f0_test_idx"])
            np.testing.assert_array_equal(data["pca_theta"], h2["f0_theta"])
    if not (ROOT / "data/raw/Mouse32-140822.nwb").is_file():
        pytest.skip("Missing recording")
    from tgml.data import load_session
    from tgml.surrogate import preferred_directions

    session = load_session(str(ROOT / "data/raw/Mouse32-140822.nwb"), 0.2, 3)
    count = session.counts[:, session.unit_group == "adn"]
    train, test = data["train_idx"], data["test_idx"]
    np.testing.assert_array_equal(count[test[data["clip_idx"]]], data["clip_counts"])
    np.testing.assert_allclose(preferred_directions(count[train], session.theta[train]),
                               data["preferred"])
    x = np.sqrt(count.astype(float))
    centered = x - x[train].mean(axis=0)
    _, v = np.linalg.eigh(centered[train].T @ centered[train])
    expected = centered[test] @ v[:, -1:-4:-1]
    signs = np.sign((expected * data["pca"]).sum(axis=0))
    np.testing.assert_allclose(expected * signs, data["pca"], atol=1e-6)


def test_stage_uses_rigid_positions_and_one_scale_for_both_codes(data):
    from video.blender.shots import _oriented

    for name in ("grae", "surrogate_grae"):
        points, curve, dest = _oriented(data, name)
        # Distances to each of three non-collinear landmarks determine the
        # point positions up to the same rigid transform as the curve.
        for k in (0, len(curve) // 3, len(curve) * 2 // 3):
            actual = np.linalg.norm(points - curve[k], axis=1)
            raw = data[name + "_code"] - data[name + "_curve"][k]
            np.testing.assert_allclose(actual, np.linalg.norm(raw, axis=1), atol=1e-10)
        np.testing.assert_array_equal(dest, data[name + "_circle"])


def test_comparison_uses_one_common_scale_even_during_reveal(data):
    from video.blender.shots import exposures

    scene = replace(_timeline([2, 7, 12, 16, 25, 32, 44]), id="s6_main")
    data = dict(data)
    compared = 0
    for i in range(44 * FPS, 45 * FPS, 2):
        for stage, _ in exposures(scene, i, data):
            clouds = [p for p, _, _ in stage.particles["matte"]
                      if len(p) == len(data["code_theta"])]
            if len(clouds) == 2:
                scales = []
                for points, name in zip(clouds, ("surrogate_grae", "grae")):
                    raw = data[name + "_code"]
                    scales.append(np.linalg.norm(points[1] - points[0])
                                  / np.linalg.norm(raw[1] - raw[0]))
                assert scales[0] == pytest.approx(scales[1])
                compared += 1
    assert compared > 0


def test_hook_dissolves_title_without_drawing_reticle_on_arena(data):
    from video.blender.shots import exposures

    scene = replace(_timeline([2, 8, 13, 21]), id="s1_hook")
    layers = exposures(scene, round(2.8 * FPS), dict(data))
    assert len(layers) == 2
    assert sum(weight for _, weight in layers) == pytest.approx(1)
    assert len(layers[0][0].particles["matte"][0][0]) == len(data["pca"])
    assert all(len(p) < 100 for p, _, _ in layers[1][0].particles["matte"])


def test_31_mounts_keep_true_directions_and_can_all_be_seen(data):
    from video.blender.shots import exposures

    scene = replace(_timeline([2, 8, 13, 21]), id="s1_hook")
    data = dict(data)
    seen = np.zeros(31, dtype=bool)
    for i in range(10 * FPS, 13 * FPS, 3):
        stage = exposures(scene, i, data)[0][0]
        tops, radii, _ = next(group for group in stage.particles["pearl"] if len(group[0]) == 31)
        feet, _, _ = next(group for group in stage.particles["matte"] if len(group[0]) == 31)
        np.testing.assert_allclose(tops[:, :2], feet[:, :2])
        _, heights, _ = sample_clip(dict(data, clip_counts=np.sqrt(data["clip_counts"])),
                                    i / FPS - scene.local(0)[0])
        delta_z = (tops - feet)[:, 2]
        assert np.corrcoef(heights, delta_z)[0, 1] > 1 - 1e-10
        # Every foot is on the ray defined by that unit's direction. Recover
        # their shared origin by intersecting the perpendicular constraints.
        direction = unit_xy(data["preferred"])
        side = unit_xy(data["preferred"] + np.pi / 2)
        origin = np.linalg.lstsq(side, (side * feet[:, :2]).sum(axis=1), rcond=None)[0]
        delta = feet[:, :2] - origin
        np.testing.assert_allclose(delta / np.linalg.norm(delta, axis=1)[:, None], direction)
        q = tops @ stage.basis[:2].T
        apart = np.linalg.norm(q[:, None] - q[None, :], axis=2)
        seen |= ((apart > radii[:, None] + radii[None, :]) | np.eye(31, dtype=bool)).all(axis=1)
    assert seen.all()


@pytest.mark.parametrize("name, time", [("grae", 29), ("surrogate_grae", 44)])
def test_actual_3d_beads_and_ticks_match_periodic_shares(data, name, time):
    from video.blender.shots import exposures

    scene = replace(_timeline([2, 7, 12, 16, 25, 32, 44]), id="s6_main")
    stage = exposures(scene, time * FPS, dict(data))[0][0]
    ticks, beads = (p for p, _, _ in stage.particles["pearl"] if len(p) == 12)
    center = ticks[:, :2].mean(axis=0)
    tick_vectors = ticks[:, :2] - center
    np.testing.assert_allclose(tick_vectors / np.linalg.norm(tick_vectors, axis=1)[:, None],
                               unit_xy(TAU * np.arange(12) / 12), atol=1e-12)
    vectors = beads[:, :2] - center
    np.testing.assert_allclose(np.ptp(np.linalg.norm(vectors, axis=1)), 0, atol=1e-10)
    angles = np.unwrap(np.arctan2(vectors[:, 1], vectors[:, 0]))
    shares = np.diff(np.r_[angles, angles[0] + TAU]) / TAU
    project = fourier_curve_geometry(data[name + "_coefs"])
    np.testing.assert_allclose(shares, project["arc_share"], rtol=0, atol=1e-12)


def test_outlook_adds_an_empty_outline_then_dissolves_only_the_needle(data):
    from video.blender.shots import exposures

    scene = replace(_timeline([1, 7, 13, 19, 25]), id="s9_outlook", end=123 + 30)
    data = dict(data)
    opening, pair, sleep, end = [
        exposures(scene, t * FPS, data) for t in (12, 18, 22, 25)]
    assert len(opening) == len(pair) == len(end) == 1
    assert len(sleep) == 2 and sum(w for _, w in sleep) == pytest.approx(1)
    assert all(0 < w < 1 for _, w in sleep)
    # Separate dashes have real gaps. The plan contributes no observations.
    before, after = opening[0][0], pair[0][0]
    extra = len(after.meshes) - len(before.meshes)
    assert extra >= 12
    dashes = [v for v, _, _ in after.meshes[-extra:]]
    for a, b in zip(dashes, dashes[1:] + dashes[:1]):
        assert np.linalg.norm(a[:, None] - b, axis=-1).min() > 3
    for kind in before.particles:
        assert ([len(p) for p, _, _ in before.particles[kind]]
                == [len(p) for p, _, _ in after.particles[kind]])
    for stage, _ in opening + pair + sleep:
        clouds = [p for p, _, _ in stage.particles["matte"] if len(p) > 100]
        assert len(clouds) == 1 and len(clouds[0]) == len(data["grae_code"])
        # Left-hand landmarks use c(theta). The right-hand ruler has twelve
        # uniformly spaced positions in true head-direction coordinates.
        real, ticks = (p for p, _, _ in stage.particles["pearl"] if len(p) == 12)
        assert (real.mean(axis=0) - ticks.mean(axis=0)) @ stage.right < 0
        centered = ticks[:, :2] - ticks[:, :2].mean(axis=0)
        np.testing.assert_allclose(centered / np.linalg.norm(centered[0]),
                                   unit_xy(TAU * np.arange(12) / 12), atol=1e-12)
    # The trail belongs to the arrow. Neither survives into sleep.
    assert len(after.particles["matte"]) > len(end[0][0].particles["matte"]) == 1
    assert len(sleep[0][0].particles["matte"]) > len(sleep[1][0].particles["matte"]) == 1
    tail = exposures(scene, scene.n_frames - 1, data)[0][0]
    last_word = exposures(scene, round(scene.local(4)[1] * FPS), data)[0][0]
    assert 0 < np.linalg.norm(tail.basis - last_word.basis) < 0.05
    for frame in range(scene.n_frames - round(3.5 * FPS), scene.n_frames, 5):
        ((stage, weight),) = exposures(scene, frame, data)
        assert weight == 1 and stage.bounds()[1][0] < 0
        assert [len(p) for p, _, _ in stage.particles["pearl"]] == [12]
        assert len(stage.meshes) == 14  # tube and highlight, twelve bead bezels


@pytest.mark.parametrize("scene_id", ["s1_hook", "s6_main", "s9_outlook"])
def test_camera_and_projected_stage_across_cues(data, scene_id):
    from video.blender.geometry import HEIGHT, WIDTH
    from video.blender.shots import exposures

    if not (CACHE.parent / "audio/durations.json").is_file():
        pytest.skip("Requires local caption timing")
    data = dict(data)
    timing = next(s for s in schedule() if s.id == scene_id)
    samples = set(preview_indices(timing.n_frames - 1, 48))
    for c in timing.captions:
        for bound in timing.local(c.index):
            samples.update((round(bound * FPS) - 1, round(bound * FPS)))
    for i in sorted(samples):
        layers = exposures(timing, i, data)
        assert sum(w for _, w in layers) == pytest.approx(1)
        for stage, _ in layers:
            lo, hi = stage.bounds()
            assert (np.maximum(-lo, hi) < np.array([WIDTH, HEIGHT]) / 2).all()
            np.testing.assert_allclose(stage.basis, layers[0][0].basis)
        following = exposures(timing, i + 1, data)[0][0]
        assert np.linalg.norm(following.basis - layers[0][0].basis) < 0.05


@pytest.mark.parametrize("scene_id", ["s1_hook", "s6_main", "s9_outlook"])
def test_visible_window_colours_match_direction_map(data, scene_id):
    from scipy.spatial import cKDTree
    from video.blender.shots import exposures

    path = CACHE / scene_id
    if not (path / "meta.json").is_file() or not (CACHE.parent / "audio/durations.json").is_file():
        pytest.skip("Complete render and audio cache required")
    timing = next(s for s in schedule() if s.id == scene_id)
    scene = exposures(timing, 0, dict(data))[0][0]
    points, radius, _ = scene.particles["matte"][0]
    hd = data["pca_theta" if scene_id == "s1_hook" else "code_theta"]
    assert len(points) == len(hd)
    x0, y0, x1, y1 = style.STAGE_3D
    center = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    screen = (points @ scene.basis[:2].T) * [1, -1] + center
    # Only for this pixel check, exclude centres occluded by other windows.
    clear = cKDTree(screen).query(screen, k=2)[0][:, 1] > 2 * radius
    assert clear.sum() > 50
    with Image.open(path / "frame_00000.png") as image:
        x, y = np.floor(screen[clear] * image.width / style.WIDTH).astype(int).T
        pixels = np.asarray(image.convert("RGB"))[y, x] / 255
    expected = style.hd_color(hd[clear])
    assert np.median(np.linalg.norm(pixels - expected, axis=1)) < 0.14
    assert np.median(np.ptp(pixels, axis=1) / np.ptp(expected, axis=1)) > 0.75


@pytest.mark.parametrize("scene_id", ["s1_hook", "s6_main", "s9_outlook"])
def test_completed_frame_contract(scene_id):
    from video.blender.render import _key, _raw_key

    path = CACHE / scene_id
    if not (path / "meta.json").is_file() or not (CACHE.parent / "audio/durations.json").is_file():
        pytest.skip("Complete render and audio cache required")
    timing = next(s for s in schedule() if s.id == scene_id)
    meta = json.loads((path / "meta.json").read_text())
    assert meta["complete"] and meta["timing_key"] == timing.key
    assert meta["labels"] is True and meta["render_key"] != meta["raw_key"]
    raw = json.loads((path / "raw/meta.json").read_text())
    assert raw["complete"] and raw["timing_key"] == timing.key
    assert raw["raw_key"] == meta["raw_key"] == _raw_key(scene_id)
    assert meta["render_key"] == _key(scene_id)
    assert 1 <= meta["workers"] <= 7 and 1 <= meta["label_workers"] <= 7
    assert meta["n_frames"] == timing.n_frames and meta["fps"] == FPS
    for directory in (path, path / "raw"):
        assert sorted(p.name for p in directory.glob("*.png")) == [
            f"frame_{i:05d}.png" for i in range(timing.n_frames)]
    for i in preview_indices(timing.n_frames, 12):
        with Image.open(path / f"frame_{i:05d}.png") as im:
            assert im.size == (meta["width"], meta["height"])
            assert im.width >= 1280 and im.width * 9 == im.height * 16
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255
        x0, y0, x1, y1 = np.rint(np.array(style.STAGE_3D) * im.width / style.WIDTH).astype(int)
        assert (rgb[y0:y1, x0:x1].max(axis=2) > 0.55).sum() > 100
        if scene_id == "s9_outlook" and i >= timing.n_frames - round(3.5 * FPS):
            assert rgb[y0:y1, (x0 + x1) // 2:x1].max() < .14
        rgb[y0:y1, x0:x1] = style.hex_to_rgb(style.BACKGROUND)
        assert np.abs(rgb - style.hex_to_rgb(style.BACKGROUND)).max() < 0.02


def test_blender_import_optional():
    pytest.importorskip("bpy")
    from video.blender import render
    from video.blender.studio import Studio

    assert render.MAX_WORKERS <= 7
    assert callable(Studio.frame)


def test_project_uses_ortho_camera_and_inverts_screen_y():
    from video.blender.geometry import Stage

    camera = Stage(-0.65, 1.1)
    points = [camera.at(24, 44, d) for d in (-300, 0, 870)]
    np.testing.assert_allclose(camera.project(points), [[684, 486]] * 3)
    np.testing.assert_allclose(Stage(0, np.pi / 2).project([60, -50, 0]), [720, 580])
    # Same fixed world location must move under a change in camera yaw.
    np.testing.assert_allclose(Stage(np.pi / 2, np.pi / 2).project([60, -50, 0]),
                               [610, 590])


@pytest.mark.parametrize("scene_id, seconds", [
    ("s1_hook", 6), ("s6_main", 28), ("s6_main", 43), ("s9_outlook", 6),
])
def test_projected_cardinal_ticks_in_face_on_hold(data, scene_id, seconds):
    from video.blender.shots import exposures

    scene = replace(_timeline([2, 8, 13, 20, 26, 32, 44]), id=scene_id)
    stage = exposures(scene, seconds * FPS, dict(data))[0][0]
    if scene_id == "s1_hook":
        # The 72 tick cylinders have four cross sections of eight vertices.
        vertices, colors, _ = stage.meshes[1]
        ticks = vertices.reshape(72, 4, 8, 3)[::6, 2].mean(axis=1)
        hues = colors.reshape(72, 4, 8, 3)[::6, 2].mean(axis=1)
    else:
        groups = [(p, c) for p, _, c in stage.particles["pearl"] if len(p) == 12]
        ticks, hues = groups[-1 if scene_id == "s9_outlook" else 0]
    np.testing.assert_allclose(hues[[0, 3]], style.hd_color([0, np.pi / 2]), atol=1e-6)
    projected = (ticks - ticks.mean(axis=0)) @ stage.basis[:2].T
    angles = np.degrees(np.arctan2(projected[:, 1], projected[:, 0]))
    np.testing.assert_allclose(angles[[0, 3]], [0, 90], atol=0.5)
    assert np.all(np.diff(np.unwrap(np.radians(angles))) > 0)


@pytest.mark.parametrize("scene_id, seconds", [
    ("s1_hook", 6), ("s6_main", 26), ("s9_outlook", 16),
])
def test_cardinal_hues_at_rendered_tick_positions(data, scene_id, seconds):
    """Identify the four rendered hues independently of the mesh colours."""
    from video.blender.shots import exposures

    path = CACHE / scene_id
    if not (path / "meta.json").is_file():
        pytest.skip("Requires a complete render")
    scene = _cached_scene(scene_id)
    index = seconds * FPS
    stage = exposures(scene, index, dict(data))[0][0]
    if scene_id == "s1_hook":
        ticks = stage.meshes[1][0].reshape(72, 4, 8, 3)[::6].mean(axis=(1, 2))
    else:
        groups = [p for p, _, _ in stage.particles["pearl"] if len(p) == 12]
        ticks = groups[-1 if scene_id == "s9_outlook" else 0]
    with Image.open(path / f"frame_{index:05d}.png") as image:
        rgb = np.asarray(image)
        xy = stage.project(ticks) * image.width / style.WIDTH
        samples = np.array([np.median(rgb[y-2:y+3, x-2:x+3], axis=(0, 1))
                            for x, y in np.floor(xy).astype(int)])

    def chroma(colors):
        # Neutral glints and brightness variations do not define the hue.
        vec = colors - colors.mean(axis=1, keepdims=True)
        return vec / np.linalg.norm(vec, axis=1, keepdims=True)

    similarity = chroma(samples) @ chroma(style.hd_color(np.arange(4) * np.pi / 2)).T
    assert np.all(similarity.max(axis=0) > .98)
    x, y = (xy[similarity.argmax(axis=0)] - xy.mean(axis=0)).T
    observed = np.unwrap(np.arctan2(-y, x))
    np.testing.assert_allclose(np.degrees(observed), [0, 90, 180, 270], atol=.5)


def test_rendered_outlook_has_real_gaps_and_a_sleep_dial_without_the_needle(data):
    from video.blender.geometry import xyz
    from video.blender.shots import exposures

    scene = _cached_scene("s9_outlook")
    path = CACHE / scene.id
    if not (path / "meta.json").is_file():
        pytest.skip("Requires a complete render")
    data = dict(data)
    # The second-animal outline now grows halfway through the cue.
    for caption, fraction in ((2, .80), (3, .92)):
        start, stop = scene.local(caption)
        frame = round((start + fraction * (stop - start)) * FPS)
        stage = exposures(scene, frame, data)[0][0]
        with Image.open(path / f"frame_{frame:05d}.png") as image:
            scale = image.height / style.HEIGHT
            pixels = np.asarray(image)
        center = stage.anchors["plan"]
        radius = np.median(np.linalg.norm(stage.meshes[-1][0] - center, axis=1))
        outline = center + radius * xyz(unit_xy(np.arange(720) * TAU / 720))
        x, y = np.floor(stage.project(outline) * scale).astype(int).T
        lit = pixels[y, x].max(axis=1) > 110
        assert np.count_nonzero(lit & ~np.roll(lit, 1)) == 24
        assert .45 < lit.mean() < .8
        x, y = np.rint(stage.project(stage.anchors["ruler"]) * scale).astype(int)
        inner, outer = round(70 * scale), round(198 * scale)
        hub = pixels[y-inner:y+inner, x-inner:x+inner]
        ruler = pixels[y-outer:y+outer, x-outer:x+outer]
        assert ruler.max() > 200
        if caption == 2:
            assert hub.max() > 200
        else:
            assert hub.max() < 110


def test_pillar_dimming_preserves_hue_and_saturation():
    from video.blender.shots import pillar_color

    angles = np.arange(360) * TAU / 360
    bright = style.hd_color(angles)
    for level in (0, 0.15, 0.5, 1):
        rgb = pillar_color(angles, np.full_like(angles, level))
        gain = rgb / bright
        np.testing.assert_allclose(np.ptp(gain, axis=1), 0, atol=1e-10)
        assert np.all((gain >= 0.59) & (gain <= 1.01))
        if level == 0:
            assert gain.max() < 0.8
        if level == 1:
            np.testing.assert_allclose(rgb, bright)


def test_needle_facets_and_tip_are_chromatic_tail_is_short_and_neutral():
    from video.blender.geometry import Stage
    from video.blender.shots import _needle

    for angle in np.radians([0, 60, 90, 178, 215, 270, 338]):
        stage = Stage(0, 1.25)
        _needle(stage, np.zeros(3), 100, np.full(46, angle), 1)
        head, tail = stage.meshes
        np.testing.assert_allclose(np.ptp(head[1] / style.hd_color(angle), axis=1),
                                   0, atol=1e-10)
        assert np.ptp(tail[1], axis=1).max() < 0.015 and tail[1].max() < 0.4
        assert np.linalg.norm(tail[0][-1]) < 0.4 * np.linalg.norm(head[0][-1])
        _, _, tip = stage.particles["matte"][-1]
        np.testing.assert_allclose(tip[0], style.hd_color(angle))


def _cached_scene(scene_id):
    if not (CACHE.parent / "audio/durations.json").is_file():
        pytest.skip("Requires local caption timing")
    return next(s for s in schedule() if s.id == scene_id)


@pytest.mark.parametrize("scene_id, seconds, required", [
    ("s1_hook", 1, ()),
    ("s1_hook", 6, ()),
    ("s1_hook", 11, ("31 neurons",)),
    ("s1_hook", 15, ()),
    ("s1_hook", 23, ()),
    ("s6_main", 10, ("recorded cells",)),
    ("s6_main", 16, ("recorded cells",)),
    ("s6_main", 20, ("recorded cells",)),
    ("s6_main", 26, ("recorded cells",)),
    ("s6_main", 36, ("simulated cells",)),
    ("s6_main", 41, ("simulated cells",)),
    ("s6_main", 45, ("recorded cells", "simulated cells")),
    ("s9_outlook", 2, ("learned ring", "ruler")),
    ("s9_outlook", 12, ("learned ring", "ruler")),
    ("s9_outlook", 15, ()),
    ("s9_outlook", 16, ("second animal",)),
    ("s9_outlook", 20, ("second animal", "REM sleep")),
    ("s9_outlook", 26, ()),
])
def test_exact_label_cues_and_colour(data, scene_id, seconds, required):
    from video.blender.labels import labels_for_frame

    timing = _cached_scene(scene_id)
    frame = round(seconds * FPS)
    labels = labels_for_frame(timing, frame, dict(data))
    visible = {" ".join(label.text.split()): label for label in labels if label.alpha > .95}
    assert set(visible) == set(required)
    if not required:
        assert not labels
    for name in required:
        bright = name in ("recorded cells", "simulated cells")
        color = style.TEXT if bright else style.TEXT_DIM
        assert visible[name].color == color
        assert visible[name].size == (47 if bright else 48)
    # Check actual ink separately from the colour of the moving instruments.
    # During the handoff to the PC view there are frames with no text.
    path = CACHE / scene_id
    if (path / "meta.json").is_file() and (path / "raw/meta.json").is_file():
        filename = f"frame_{frame:05d}.png"
        with Image.open(path / filename) as image, Image.open(path / "raw" / filename) as raw:
            if not required:
                np.testing.assert_array_equal(image, raw)
            for name in required:
                label = visible[name]
                box = tuple(round(v * image.height / style.HEIGHT) for v in label.box)
                ink = np.asarray(image.crop(box)).astype(float)
                base = np.asarray(raw.crop(box)).astype(float)
                color = np.array(style.hex_to_rgb(label.color)) * 255
                assert (np.linalg.norm(ink - base, axis=2) > 50).sum() > 150
                assert (np.linalg.norm(ink - color, axis=2) < 8).sum() > 40


@pytest.mark.parametrize("scene_id", ["s1_hook", "s6_main", "s9_outlook"])
def test_labels_follow_anchor_and_exclude_overlay_bands(data, scene_id):
    from video.blender.labels import _mask, labels_for_frame

    timing = _cached_scene(scene_id)
    x0, y0, x1, y1 = style.STAGE_3D
    samples = set(preview_indices(timing.n_frames, 60))
    for c in timing.captions:
        samples.update(round(timing.local(c.index)[0] * FPS) + f for f in (-5, 2, 7, 14))
    data = dict(data)
    partial = []
    offsets = {}
    for i in sorted(samples):
        labels = labels_for_frame(timing, i, data)
        if scene_id == "s9_outlook" and i >= timing.n_frames - round(3.5 * FPS):
            assert not labels
        boxes = []
        for label in labels:
            assert 0 < label.alpha <= 1
            partial.append(label.alpha)
            left, top, right, bottom = label.box
            assert x0 < left < right < x1 and y0 < top < bottom < y1
            if scene_id == "s6_main" and i / FPS < timing.local(5)[0]:
                # Leave clearance for the 2-D single-fit note centred at y=912.
                assert bottom <= 880  # Half-open bounds, last ink row at most 879.
            assert label.size >= 34 and bottom - top >= 34
            for line in label.text.splitlines():
                assert _mask(line, label.size).height >= 34
            for a, b, c, d in boxes:
                assert right < a or left > c or bottom < b or top > d
            boxes.append(label.box)
            offset = np.array([(left + right) / 2, (top + bottom) / 2]) - label.anchor
            np.testing.assert_allclose(offset, offsets.setdefault(label.text, offset), atol=1)
    assert any(0.02 < a < 0.98 for a in partial)


def test_recorded_name_follows_beads_and_lasts_until_dissolve(monkeypatch):
    from video.blender import labels
    from video.blender.geometry import Stage

    stage = Stage(0, 1.2)
    stage.anchors["grae"] = stage.at(0, 33)
    monkeypatch.setattr(labels, "exposures", lambda *_: [(stage, 1)])
    scene = replace(_timeline([1, 5, 10, 15, 25, 32, 42]), id="s6_main")
    beads, hold, swap, pair = (scene.local(i)[0] for i in range(3, 7))
    # The tag now enters with caption 1, as soon as the recorded ring is on stage.
    start = round(scene.local(1)[0] * FPS)
    end = round((swap + .22 * (pair - swap)) * FPS)
    assert not labels.labels_for_frame(scene, start, {})
    for frame in range(start + 1, end):
        name, = labels.labels_for_frame(scene, frame, {})
        assert name.text == "recorded cells" and name.color == style.TEXT
        assert name.box[3] <= 880
        if start + 9 <= frame <= end - 9:
            assert name.alpha == 1
        else:
            assert 0 < name.alpha < 1
    assert not labels.labels_for_frame(scene, end, {})


def test_label_clock_uses_shifted_local_captions_and_nine_frame_fade(monkeypatch):
    from video.blender import labels
    from video.blender.geometry import Stage

    stage = Stage(-.7, .9)
    stage.anchors["grae"] = stage.at(-257, 25)
    stage.anchors["ruler"] = stage.at(254, 33)
    stage.anchors["plan"] = stage.at(-257, -175)
    monkeypatch.setattr(labels, "exposures", lambda *_: [(stage, 1)])
    for shift in (0, 4):
        scene = replace(_timeline(np.array([1, 7, 13, 19, 25]) + shift), id="s9_outlook")
        cut = (13 + shift) * FPS
        for frame in (1, 9, cut - 9, cut - 1):
            ring, ruler = labels.labels_for_frame(scene, frame, {})
            assert ring.text == "learned ring"
            assert ruler.text == "ruler"
            assert ring.box[2] < ruler.box[0]
            for label in (ring, ruler):
                assert label.box[1] > label.anchor[1]
                assert label.color == style.TEXT_DIM
                if frame in (1, cut - 1):
                    assert 0 < label.alpha < .05
                else:
                    assert label.alpha == 1
        assert not labels.labels_for_frame(scene, cut, {})
        start = (19 + shift) * FPS
        animal = (cut + start) // 2
        assert not labels.labels_for_frame(scene, animal, {})
        assert [tag.text for tag in labels.labels_for_frame(scene, start - 1, {})] == [
            "second animal"]
        for cue, text in ((animal, "second animal"), (start, "REM sleep")):
            fade = [next(tag.alpha for tag in labels.labels_for_frame(scene, cue + i, {})
                         if tag.text == text) for i in range(1, 11)]
            assert np.all(np.diff(fade[:9]) > 0)
            assert fade[0] < .05 and fade[-1] == fade[-2] == 1
        last = scene.n_frames - round(3.5 * FPS)
        assert not labels.labels_for_frame(scene, last, {})


def test_fallback_font_fits_the_stage_without_helvetica(monkeypatch, tmp_path):
    from video.blender import labels
    from video.blender.geometry import Stage

    stage = Stage(0, 1.2)
    stage.anchors.update({"units": stage.at(262, -241),
                          "grae": stage.at(0, 33),
                          "grae_arc": stage.at(-182, 196),
                          "ruler": stage.at(279, 25),
                          "surrogate_grae": stage.at(275, 24)})
    monkeypatch.setattr(labels, "FONT", tmp_path / "unavailable.ttc")
    monkeypatch.setattr(labels, "exposures", lambda *_: [(stage, 1)])
    labels._mask.cache_clear()
    try:
        for scene_id, sec in (("s1_hook", 10), ("s6_main", 23), ("s6_main", 28),
                              ("s6_main", 45), ("s9_outlook", 10)):
            scene = replace(_timeline([2, 8, 13, 20, 26, 32, 44]), id=scene_id)
            if scene_id == "s9_outlook":
                stage.anchors["grae"] = stage.at(-257, 25)
            blocks = labels.labels_for_frame(scene, sec * FPS, {})
            assert blocks
            for block in blocks:
                assert block.box[2] < style.STAGE_3D[2]
                assert block.box[3] - block.box[1] >= 34
                if scene_id == "s6_main" and sec < scene.local(5)[0]:
                    assert block.box[3] <= 880
    finally:
        labels._mask.cache_clear()


def test_rendered_tip_hue_and_neutral_tail(data):
    import colorsys
    from video.blender.shots import exposures

    path = CACHE / "s1_hook"
    if not (path / "meta.json").is_file() or not (path / "raw").is_dir():
        pytest.skip("Requires complete labelled frames")
    timing = _cached_scene("s1_hook")
    data = dict(data)
    for i in [*np.linspace(135, 593, 17).round().astype(int), 234]:
        stage = exposures(timing, i, data)[-1][0]
        theta = sample_clip(data, i / FPS - timing.local(0)[0])[0]
        # Both the PC and the dial leave 46-sample trails. Locate the
        # actual needle by its two meshes, then sample the lit blade.
        head, tail = [v for v, _, _ in stage.meshes if len(v) == 8]
        blade = .72 * head[-1] + .28 * head[:4].mean(0)
        tip = next(p[0] for p, _, _ in reversed(stage.particles["matte"]) if len(p) == 46)
        back = .42 * tail[-1] + .58 * tail[:4].mean(0)
        file = f"frame_{i:05d}.png"
        with Image.open(path / file) as image:
            xy = np.floor(stage.project([tip, blade, back]) * image.width / style.WIDTH).astype(int)
            rgb = np.asarray(image)
            tip_rgb, blade_rgb, tail_rgb = rgb[xy[:, 1], xy[:, 0]] / 255.
        expected, saturation, _ = colorsys.rgb_to_hsv(*style.hd_color(theta))
        for color in (tip_rgb, blade_rgb):
            hue, sat, _ = colorsys.rgb_to_hsv(*color)
            assert 360 * abs((hue - expected + .5) % 1 - .5) < 8
            assert sat > .80 * saturation
        assert np.ptp(tail_rgb) < .05 and max(tail_rgb) < .46
