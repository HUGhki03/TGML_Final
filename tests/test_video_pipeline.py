"""Contracts shared by both video interpreters, independent of Blender and TTS."""
import csv
import json
import subprocess

import numpy as np
import pytest

from video.timing import Caption, ROOT, SceneTiming, load_script


@pytest.fixture
def scene() -> SceneTiming:
    return SceneTiming("sample", "results", "Example", 59.2, 66.6, (
        Caption(0, "One, two.", 59.9996, 61.125, "first.wav"),
        Caption(1, "A 30° turn.", 62.132, 66.0, "second.wav"),
    ))


@pytest.fixture(scope="module")
def video_python():
    runtime = ROOT / ".venv-video/bin/python"
    if not runtime.is_file() or subprocess.run([
        str(runtime), "-c",
        "from importlib.util import find_spec as f; "
        "raise SystemExit(any(f(m) is None for m in ('skia', 'PIL', 'numpy', 'yaml')))",
    ], cwd=ROOT).returncode:
        pytest.skip("Install the separate video runtime to exercise scene drawing")
    return str(runtime)


def test_all_on_screen_items_resolve():
    from video.scenes.values import storyboard_values, resolve

    script = load_script()
    values = storyboard_values()
    for scene in script["scenes"]:
        for item in scene["on_screen"]:
            text = resolve(item, values, script["meta"])
            assert "{" not in text and "}" not in text
    assert resolve("{meta.author} {GI}°", values, script["meta"]) == (
        script["meta"]["author"] + " " + values["GI"] + "°"
    )
    assert resolve("{x-y}", {"x-y": "2.00"}, {}) == "2.00"
    for name in ("invalid", "meta.invalid"):
        with pytest.raises(ValueError, match="invalid"):
            resolve("{" + name + "}", values, script["meta"])


def test_version_three_storyboard_and_timing():
    from video.build import _plan
    from video.scenes.values import storyboard_values, resolve

    script = load_script()
    scenes = script["scenes"]
    assert [len(s["narration"]) for s in scenes] == [4, 5, 7, 3, 5, 7, 3, 5, 5]
    assert scenes[1]["on_screen"] == ["Information", "Topology", "Metric"]
    assert scenes[3]["section"] == "approach"
    assert scenes[3]["on_screen"] == ["AE", "GRAE", "step {steps}"]
    assert scenes[4]["on_screen"][-1].startswith("pilot ")
    assert scenes[5]["on_screen"][:3] == [
        "GRAE {graeKnn}°", "supervised {supervisedKnn}°", "Bayes {bayes}°"]
    assert scenes[5]["on_screen"][-1] == "simulated {surGM}°"
    assert scenes[6]["on_screen"][-1] == "within {margin}°"
    assert scenes[7]["on_screen"][4:6] == ["head", "decoy"]
    values = storyboard_values()
    for scene in scenes:
        for item in scene["on_screen"]:
            label = resolve(item, values, script["meta"])
            assert len(label.split()) <= 4 and len(label) <= 30, label
            assert not any(x in label.lower() for x in (
                "(", ")", "one fit", "fold 0", "schematic", "post hoc"))
    if (ROOT / "video/cache/audio/durations.json").is_file():
        shots, cut = _plan(script, [], False, True)
        assert cut[-1].end == pytest.approx(289.839, abs=.001)
        assert [s.count for s in shots] == [728, 666, 1486, 547, 1258, 1390, 576, 1244, 800]


def test_neighbour_comparison_reads_natural_coverage_table_two():
    from video.scenes.values import storyboard_values

    table = json.loads((ROOT / "results/full/h2_table2.json").read_text())
    values = storyboard_values()
    rows = {r["model"]: r for r in table["rows"] if r["coverage"] == "natural"}
    assert values["supervisedKnn"] == f"{rows['sup']['knn']:.1f}"
    assert values["graeKnn"] == f"{rows['grae']['knn']:.1f}"
    assert values["GI"] == f"{rows['grae']['knn'] - rows['sup']['knn']:.1f}"


def test_illustration_inputs_are_existing_held_out_codes():
    from video.build import _inputs

    archive = ROOT / "results/full/h2_predictions.npz"
    if not archive.is_file() or not (ROOT / "video/cache/data.npz").is_file():
        pytest.skip("Requires archived predictions and local snapshots")
    data, _ = _inputs()
    with np.load(archive, allow_pickle=False) as h2:
        np.testing.assert_array_equal(data["theta0"], h2["f0_theta"])
        np.testing.assert_array_equal(data["test_idx"], h2["f0_test_idx"])
        for i, model in enumerate(("ae", "grae", "sup", "hybrid")):
            np.testing.assert_array_equal(
                data["arm_codes"][i], h2[f"f0_s0_natural_{model}_code"])


def test_make_data_rejects_missing_or_changed_snapshots_without_fitting(tmp_path, monkeypatch):
    from video import make_data

    monkeypatch.setattr(make_data, "CACHE", tmp_path)
    with pytest.raises(ValueError, match="data.npz"):
        make_data.verify_cache()
    (tmp_path / "data.npz").write_bytes(b"not a display archive")
    (tmp_path / "data.json").write_text(json.dumps({"sha256": "incorrect"}))
    with pytest.raises(ValueError, match="data.npz"):
        make_data.verify_cache()


def test_publishing_preserves_unchanged_outputs_only(tmp_path):
    """An identical rebuild need not replace files in a synced folder."""
    from video.compose import _publish

    target = tmp_path / "out.mp4"
    verified = tmp_path / "verified.mp4"
    verified.write_bytes(b"version a")
    _publish(verified, target)
    assert target.read_bytes() == b"version a"
    original = target.stat().st_ino
    verified.write_bytes(b"version a")
    _publish(verified, target)
    assert target.stat().st_ino == original
    verified.write_bytes(b"version b")
    _publish(verified, target)
    assert target.read_bytes() == b"version b"


def test_timing_exports(scene, tmp_path):
    from video.compose import write_timing

    write_timing([scene], tmp_path)
    assert (tmp_path / "captions.srt").read_text().strip() == (
        "1\n00:01:00,000 --> 00:01:01,125\nOne, two.\n\n"
        "2\n00:01:02,132 --> 00:01:06,000\nA 30° turn."
    )
    with (tmp_path / "timing.csv").open(newline="") as source:
        reader = csv.DictReader(source)
        assert reader.fieldnames == ["scene", "caption", "start_s", "end_s", "text", "part"]
        rows = list(reader)
    assert len(rows) == 3
    assert not any(r["part"] for r in rows)
    assert [r["caption"] for r in rows] == ["", "0", "1"]
    assert {r["scene"] for r in rows} == {scene.id}
    for row, original in zip(rows, (scene, *scene.captions), strict=True):
        assert float(row["start_s"]) == pytest.approx(original.start, abs=.0005)
        assert float(row["end_s"]) == pytest.approx(original.end, abs=.0005)
    assert [r["text"] for r in rows[1:]] == [cap.text for cap in scene.captions]


def test_caption_parts_share_one_audio_row_and_fill_the_original_span(scene, tmp_path):
    from dataclasses import replace
    from video.compose import caption_parts, write_timing

    sentences = ("An example with 2.5°.", "Is it ordered?", "The metric differs!", "Last.")
    cap = replace(scene.captions[0], text=" ".join(sentences))
    parts = caption_parts(cap)
    assert [p.text for p in parts] == list(sentences)
    assert all(p.file == cap.file and p.index == cap.index for p in parts)
    assert parts[0].start == cap.start and parts[-1].end == cap.end
    assert all(a.end == b.start for a, b in zip(parts, parts[1:]))
    lengths = np.array([len(t) for t in sentences])
    np.testing.assert_allclose([p.end - p.start for p in parts],
                               lengths / lengths.sum() * (cap.end - cap.start))
    short = replace(cap, text="Why? The points align. Look at the circle.")
    assert [p.text for p in caption_parts(short)] == [
        "Why? The points align.", "Look at the circle."
    ]
    two = replace(cap, text="Two questions? Or just one?")
    assert caption_parts(two) == (two,)
    write_timing([replace(scene, captions=(cap,))], tmp_path)
    with (tmp_path / "timing.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["part"] for r in rows] == ["", "", "1", "2", "3", "4"]
    assert [r["text"] for r in rows] == [scene.heading, cap.text, *sentences]
    assert [r["caption"] for r in rows[1:]] == ["0"] * 5
    assert rows[1]["start_s"] == rows[2]["start_s"]
    assert rows[1]["end_s"] == rows[-1]["end_s"]
    srt = (tmp_path / "captions.srt").read_text().strip().split("\n\n")
    assert [cue.splitlines()[2] for cue in srt] == list(sentences)
    assert [cue.splitlines()[0] for cue in srt] == ["1", "2", "3", "4"]


def test_display_splits_fall_in_the_recorded_pauses():
    """The WAV, SRT and burned-in caption must agree at sentence changes."""
    from video.compose import SOURCE_HZ, _samples, caption_parts
    from video.timing import schedule

    if not (ROOT / "video/cache/audio/durations.json").is_file():
        pytest.skip("Requires the local narration cache")
    for scene in schedule():
        for c in scene.captions:
            parts = caption_parts(c)
            assert parts[0].start == c.start and parts[-1].end == c.end
            assert " ".join(p.text for p in parts) == c.text
            if len(parts) == 1:
                continue
            wav = np.frombuffer(_samples(c), "<i2").astype(float)
            for left, right in zip(parts, parts[1:]):
                assert left.end == right.start
                j = round((left.end - c.start) * SOURCE_HZ)
                pad = round(.11 * SOURCE_HZ)
                rms = np.sqrt(np.mean(wav[j-pad:j+pad] ** 2))
                assert rms < 130, (scene.id, c.index, left.text, rms)


def test_narration_uses_absolute_csv_offsets_and_detects_drift(tmp_path, monkeypatch):
    """Exercise cue-by-cue verification without macOS speech or a real encoder."""
    import wave
    from types import SimpleNamespace
    from video import compose

    hz = compose.SOURCE_HZ
    monkeypatch.setattr(compose, "ROOT", tmp_path)
    rng = np.random.default_rng(4840)
    cues = (Caption(0, "First sentence. Second sentence. Third sentence.", .2, .6, "first.wav"),
            Caption(1, "Second.", 1., 1.4, "second.wav"))
    timeline = [SceneTiming("tiny", "problem", "Test", 0., 1.6, cues)]
    for c in cues:
        signal = rng.integers(-4000, 4001, round(.4 * hz), dtype="<i2")
        with wave.open(str(tmp_path / c.file), "wb") as wav:
            wav.setparams((1, 2, hz, 0, "NONE", ""))
            wav.writeframes(signal.tobytes())

    compose.write_timing(timeline, tmp_path)
    decoded = np.frombuffer(compose._narration(timeline), "<i2").astype("<f4")
    assert not decoded[:round(.2 * hz)].any()
    assert not decoded[round(.6 * hz):hz].any()
    np.testing.assert_array_equal(decoded[hz:round(1.4 * hz)], signal)
    monkeypatch.setattr(compose, "_ffmpeg", lambda *args: SimpleNamespace(
        stdout=decoded.tobytes()))
    assert compose._check_sync(timeline, tmp_path) < 1 / hz
    decoded[hz:] = np.roll(decoded[hz:], round(.051 * hz))
    with pytest.raises(ValueError, match=r"second\.wav.*lag"):
        compose._check_sync(timeline, tmp_path)


@pytest.mark.parametrize("mutation,ok", [
    ({}, True), ({"complete": False}, False), ({"complete": 1}, False),
    ({"timing_key": "old"}, False), ({"n_frames": -1}, False),
])
def test_blender_contract(scene, tmp_path, mutation, ok):
    from video.build import accepts_footage

    path = tmp_path / "meta.json"
    assert not accepts_footage(scene, path)
    path.write_text("unfinished")
    assert not accepts_footage(scene, path)
    info = dict(complete=True, n_frames=scene.n_frames, timing_key=scene.key)
    path.write_text(json.dumps({**info, **mutation}))
    assert accepts_footage(scene, path) is ok


@pytest.mark.parametrize("name", ["s1_hook", "s6_main", "s9_outlook"])
def test_blender_render_key_invalidates_only_backed_picture(scene, tmp_path, name):
    from dataclasses import replace
    from video.build import Shot, _key

    scene = replace(scene, id=name, end=scene.start + .1)
    for i in range(scene.n_frames):
        (tmp_path / f"frame_{i:05d}.png").touch()
    shot = Shot(scene, {}, {}, [], 0, 9, 30, scene.n_frames, tmp_path)
    fallback = replace(shot, blender=None)
    info = dict(complete=True, n_frames=scene.n_frames, timing_key=scene.key)
    path = tmp_path / "meta.json"
    path.write_text(json.dumps(dict(info, render_key="old")))
    original, flat = _key(shot, "data"), _key(fallback, "data")
    path.write_text(json.dumps(dict(info, render_key="new")))
    assert _key(shot, "data") != original
    assert _key(fallback, "data") == flat


def test_registered_scatter_pairs_fits_across_doses_and_uses_grae_share():
    from tgml.config import load_config
    from video.scenes.observations import observations, scatter

    cfg = load_config()
    full = ROOT / "results/full"
    source = json.loads((full / "h4_titration.json").read_text())
    doses = [0, *cfg["nuisance"]["decoy_k"]]
    data = observations(doses, cfg["label_budget"]["n_labels"][0])
    keys = [tuple(key) for key in data["fit_keys"]]
    operations = ["baseline", "decoy_16", "decoy_24", "decoy_31"]
    assert len(set(keys)) == len(keys) == 20
    assert data["fit_errors"].shape == (4, 20, 2)
    assert data["following"].shape == (4, 20)
    assert data["following"].dtype == bool
    for i, operation in enumerate(operations):
        rows = {(r["fold"], r["seed"]): r for r in source["fits"]
                if r["model"] == "grae" and r["operation"] == operation}
        assert rows.keys() == set(keys)
        np.testing.assert_array_equal(data["fit_errors"][i], [
            [rows[k]["matched_real_mae_deg"], rows[k]["decoy_mae_deg"]] for k in keys
        ])
        np.testing.assert_array_equal(data["following"][i], [rows[k]["follows_decoy"]
                                                              for k in keys])
        real, decoy = data["fit_errors"][i].T
        np.testing.assert_array_equal(decoy < real, data["following"][i])
        dose = next(r for r in source["doses"] if r["operation"] == operation)
        assert np.mean(decoy < real) == pytest.approx(dose["grae_share_following"])
    assert data["following"][-1].sum() == 12
    # Copy order in the JSON is immaterial. Pairing must use (fold, seed).
    source["fits"].reverse()
    shuffled = scatter(source, doses)
    for key in ("fit_keys", "fit_errors", "following"):
        np.testing.assert_array_equal(shuffled[key], data[key])
    grae = next(r for r in source["fits"] if r["model"] == "grae"
                and r["operation"] == "decoy_31")
    source["fits"].append(grae)
    with pytest.raises(ValueError, match="duplicate"):
        scatter(source, doses)
    source["fits"].pop()
    grae["follows_decoy"] = not grae["follows_decoy"]
    with pytest.raises(ValueError, match="follows_decoy"):
        scatter(source, doses)
    source["fits"].remove(grae)
    with pytest.raises(ValueError, match="fit"):
        scatter(source, doses)
    c3 = json.loads((full / "h3_budget.json").read_text())["C3"]
    np.testing.assert_array_equal(data["benefit"], [c3[k] for k in ("diff", "lo", "hi")])


def test_display_data_matches_archive():
    cache = ROOT / "video/cache/data.npz"
    archive = ROOT / "results/full/h2_predictions.npz"
    if not cache.exists() or not archive.exists():
        pytest.skip("Requires local display data and full predictions")
    from video.scenes.values import macros

    fold = int(macros(ROOT / "results/full/numbers.tex")["h2_table2-figure_fold"])
    with np.load(cache) as data, np.load(archive) as original:
        for name, key in (("code", "grae"), ("sur_code", "surrogate_grae")):
            np.testing.assert_allclose(data[name], original[f"f{fold}_s0_natural_{key}_code"])
        np.testing.assert_allclose(data["theta"], original[f"f{fold}_theta"])
        assert data["steps"][0] == 0 and np.max(np.diff(data["steps"])) <= 10
        assert data["ae"].shape == data["grae"].shape
        assert data["ae"].shape[0] == len(data["steps"])
        assert data["counts"].shape == (100, 31)
        assert data["pca"].shape == (len(data["theta0"]), 3)
        assert data["decoy"].shape == (len(data["doses"]), len(data["tracked"]), 2)
        assert data["tracked"].shape == data["delayed"].shape
        assert data["decoy_test_t"].shape == data["delayed"].shape
        assert np.all(np.diff(data["decoy_test_t"]) > 0)
        assert np.isfinite(data["delayed"]).all()
        assert np.all(np.diff(data["arc"]) > 0)


def test_selected_cut_rebases_each_caption(scene):
    from dataclasses import replace
    from video.build import rebase

    second = replace(scene, id="next")
    one, two = rebase([scene, second])
    assert one.start == 0
    assert one.end == pytest.approx(scene.duration)
    assert two.start == one.end
    assert two.captions[0].start == pytest.approx(one.end + scene.local(0)[0])
    assert two.captions[1].text == scene.captions[1].text


def test_rendered_text_and_frames(check_video_scene):
    """Check real ink bounds in 1080p coordinates, even in sampled previews."""
    check_video_scene("""
from video.build import preview_checks
original = Frame.text
def measure_lines(self, text, *args, **kwargs):
    first = len(self.boxes)
    original(self, text, *args, **kwargs)
    for (x, top, r, bottom), line in self.boxes[first:]:
        if 130 <= top and bottom <= 930:
            assert 80 <= x < r <= 1840 and bottom - top >= 34 - 1e-6, (
                self.scene.id, line, x, r, bottom - top)
        else:
            assert bottom - top >= 30 - 1e-6, (self.scene.id, line, bottom - top)
Frame.text = measure_lines
preview_checks()
""")


def test_stage_guard_budget_and_heading_fade(video_python):
    subprocess.run([video_python, "-c", """
import numpy as np
from video.overlay import Frame
from video.timing import Caption, SceneTiming

heading = "An intentionally long heading with more than four words"
sub = "More than four words belong in this caption."
scene = SceneTiming("demo", "results", heading, 0., 10., (Caption(0,sub,0.,9.,""),))

def make(t=0.):
    return Frame(scene, t, {}, ["AE", "fine", "X"*31, "a b c d e"], {}, {}, 1., None)

def reject(call, token):
    try:
        call()
    except ValueError as exc:
        assert token in str(exc).lower(), (token, exc)
    else:
        raise AssertionError("Guard allowed " + token)

for string in ("X"*31, "a b c d e", "a b c d" + chr(10) + "e"):
    reject(lambda: make().text(string, 400, 400, 52, lines=2), "short")
for string in ("One fit", "fold 0", "post hoc", "schematic", "AE (test)", "Read this."):
    reject(lambda: make().text(string, 400, 400, 52), "stage")
reject(lambda: make().text("AE", 400, 400, 35), "ink")
# Nominal font bounds can include two rows of blank padding.
reject(lambda: make().text("AE", 400, 400, 44), "ink")
reject(lambda: make().text("AE", 25, 400, 50), "stage")
reject(lambda: make().tick("AE", 400, 400, 50), "tick")
f = make()
for j in range(9):
    f.tick(str(j), 120 + 160*j, 230, 48)
for j in range(8):
    f.item(0, 120 + 180*j, 350, 50)
reject(lambda: f.text("1.8°", 300, 600, 50), "eight")
reject(lambda: f.item(0, 500, 800, 50), "eight")
f = make()
f.text("error (°)", 400, 400, 48)
reject(lambda: f.text("AE", 410, 420, 50), "overlap")

def heading_ink(t):
    f = make(t)
    f.chrome(0, 9, True)
    lines = [line for _,line in f.boxes]
    assert "Head angle" not in lines and sub in lines
    assert [s for s in lines if s.endswith("°")] == ["0°"]
    box, = [b for b, s in f.boxes if s == "0°"]
    assert 10 <= box[1] < box[3] <= 120
    assert box[0] >= 1765 + 36 + 12
    assert (heading in lines) == (t < 3.4)
    return f.pixels[58:125, 80:1400, :3].max()
assert heading_ink(0) == heading_ink(3.) > heading_ink(3.2) > heading_ink(3.4)
"""], cwd=ROOT, check=True)


def test_one_label_wheel_preserves_four_cardinal_colours_and_caption_font(video_python):
    subprocess.run([video_python, "-c", """
from math import pi
import numpy as np
from video.compose import caption_parts
from video.overlay import Frame, hd, layout
from video.timing import Caption, SceneTiming, load_script

for chapter in load_script()["scenes"]:
    for line in chapter["narration"]:
        cap = Caption(0, line, 0., 1., "test.wav")
        for part in caption_parts(cap):
            assert layout(part.text, 42, 1832, 2, False)[1] == 42
scene = SceneTiming("demo", "problem", "Title", 0., 2., ())
f = Frame(scene, 0., {}, ["Small"], {}, {}, 1., None)
f.wheel((600, 500), 75)
assert [t for _, t in f.boxes] == ["0°"] and f.stage_labels == 0
assert f.boxes[0][0][0] >= 675 + 12
for i,(x,y) in enumerate(((675,500),(600,425),(525,500),(600,575))):
    rgb = f.pixels[y,x,2::-1].astype(int)
    actual = rgb @ np.array([65536, 256, 1])
    assert actual == hd(i * pi / 2), (i, actual)
for call in [lambda: f.text("Tiny", 500, 300, 29), lambda: f.item(0, 500, 300, 33),
             lambda: f.item(0, 500, 300, 42, width=79)]:
    try:
        call()
    except ValueError:
        pass
    else:
        raise AssertionError("Allowed text below the size floor")
f.items = ["rare directions"]
try:
    with f.split_item(0):
        f.text("rare", 100, 200, 66)
except ValueError as err:
    assert "Incomplete" in str(err)
else:
    raise AssertionError("Counted an incomplete item as a whole item")
assert not f.shown
with f.split_item(0):
    f.text("rare", 100, 270, 66)
    f.text("directions", 450, 270, 48, bold=True)
assert f.shown == {0}
"""], cwd=ROOT, check=True)


def test_cue_gates_and_end_card(check_video_scene):
    check_video_scene("""
from video.build import _frame

def at(n, i, phase):
    shot = shots[n-1]
    start, stop = shot.timing.local(i)
    return _frame(shot, ceil((start + (stop-start)*phase) * FPS), data, values)

def stage(f):
    return [t for box,t in f.boxes if 130 <= box[1] and box[3] <= 930]

title = _frame(shots[0], 0, data, values)
assert 0 in title.shown and all(t != "0°" for _,t in title.boxes)
for i in (0, 1, 3):
    f = at(1,i,.5)
    assert stage(f) == ["0°"] and [t for _,t in f.boxes].count("0°") == 1
assert not stage(at(1,2,.17))
assert not stage(at(2,0,.65))
for i in range(1,4):
    assert at(2,i,.88).shown == set(range(i))
assert "✗" in stage(at(2,3,.8))
assert set(stage(at(2,4,.95))) == {"?"}
assert 7 in at(3,4,.15).shown and 6 not in at(3,4,.45).shown
assert {6,7} <= at(3,4,.75).shown
assert {8,9,10} <= at(3,5,.98).shown
assert 11 in at(3,6,.085).shown
for word, before, after in (("closed", .08, .23), ("unresolved", .23, .50),
                            ("open", .50, .74)):
    assert word not in stage(at(3,6,before))
    assert word in stage(at(3,6,after))
assert {11,12,13,14} <= at(3,6,.97).shown
assert {0,1,2} <= at(4,2,.5).shown
assert set(range(4)) <= at(5,3,.96).shown
failures = stage(at(5,4,.95))
assert failures.count("✗") == 3 and failures.count("≠") == 1, failures
assert not stage(at(6,0,.5))
assert not stage(at(6,1,.30))
for c, p in ((1,.48), (1,.95), (2,.40)):
    assert {0,1,2} <= at(6,c,p).shown and 4 not in at(6,c,p).shown
assert not ({0,1,2} & at(6,2,.80).shown)
assert {3,4} <= at(6,2,.93).shown and 5 not in at(6,3,.84).shown
assert 5 in at(6,3,.95).shown and 7 not in at(6,4,.99).shown
assert 7 not in at(6,5,.55).shown and 7 in at(6,5,.82).shown
assert {3,4,5,6,7} <= at(6,6,.8).shown
assert 2 in at(7,0,.9).shown and 3 not in at(7,1,.2).shown
assert set(range(6)) <= at(7,1,.99).shown
assert 6 not in at(7,2,0).shown and {0,1,2,5,6} <= at(7,2,.49).shown
assert {0,1} <= at(8,0,.92).shown
assert 2 in at(8,1,.9).shown and 2 not in at(8,2,.15).shown
assert at(8,2,.97).shown == {3,4,5}
assert 6 not in at(8,3,.99).shown and 6 in at(8,4,.8).shown
assert not any("[" in text for text in stage(at(8,4,.8)))
for c in range(4):
    summary = stage(at(9,c,.98))
    assert summary.count("✓") == 2 and summary.count("✗") == 1, summary
    assert set(shots[-1].items[:3]) <= set(summary)
for phase in (.03, .50, 1.):
    f = at(9,4,phase)
    card = " ".join(stage(f))
    assert all(t != "0°" for _,t in f.boxes)
    for name in ["title", "author", "repo", "course"]:
        assert shots[-1].meta[name] in card, card
""")


def test_verdict_holds_and_label_budget_holds(check_video_scene):
    """Count consecutive 30 fps frames at full strength, including paired verdicts."""
    check_video_scene("""
from video.scenes import s7_labels, s9_outlook
from itertools import groupby

def exposure(shot, draw, labels, start, end):
    for i in range(ceil(start*FPS), ceil(end*FPS)):
        f = frame(shot, i/FPS)
        f.blender = shot.timing.id == "s9_outlook"
        ink = []
        origin = f.text
        def record(text, *args, **kwargs):
            if text in labels:
                ink.append((text, kwargs.get("a", 1.)))
            origin(text, *args, **kwargs)
        f.text = record
        draw(f)
        yield {t: min(a for name,a in ink if name == t) if sum(
            name == t for name,a in ink) == labels.count(t) else 0. for t in labels}

def longest(full):
    return max((len(list(run)) for visible, run in groupby(full) if visible), default=0)

shot = shots[-1]
names = [*shot.items[:3], "✓", "✓", "✗"]
opacity = [min(row.values()) for row in exposure(
    shot, s9_outlook.draw, names, shot.timing.local(0)[0], shot.timing.local(4)[0])]
assert longest(a == 1 for a in opacity) >= 4*FPS
assert min(opacity[opacity.index(1.):]) >= .65
assert .65 <= opacity[-1] <= .75
shot = shots[6]
tags = shot.items[5:7]
rows = list(exposure(shot, s7_labels.draw, tags, shot.timing.local(1)[0],
                     shot.count/FPS))
for name in tags:
    assert longest(row[name] == 1 for row in rows) >= 3*FPS, name
    assert rows[-1][name] == 1
""")


@pytest.mark.parametrize("scene", ["s7_labels", "s8_decoy"])
def test_insets_stay_active_during_the_long_holds(check_video_scene, scene):
    check_video_scene(f"""
from video.compose import _check_motion
from video.build import rebase
from PIL import Image
from importlib import import_module
shot = next(shot for shot in shots if shot.timing.id == "{scene}")
draw = import_module("video.scenes." + shot.timing.id).draw
chapter, = rebase([shot.timing])
frames = []
for i in range(ceil(chapter.duration * 3)):
    f = Frame(shot.timing, i / 3, data, shot.items, values, shot.meta, .25, None)
    draw(f)
    frames.append(np.asarray(Image.fromarray(f.pixels[33:233,20:460,2::-1]).convert("L")))
_check_motion([chapter], np.stack(frames), 3)
""")


def test_head_key_and_spike_strip_use_the_blender_clock(check_video_scene):
    check_video_scene("""
from video.blender.motion import sample_clip
from video.build import CACHE
from video.compose import caption_parts
from video.overlay import hd, unit
from video.scenes import s1_hook
from video.style import TEXT_COLUMN

shot = shots[0]
origin = shot.timing.local(0)[0]
if (CACHE / "blender/data3d.npz").is_file():
    with np.load(CACHE / "blender/data3d.npz", allow_pickle=False) as archive:
        plate = dict(archive)
    np.testing.assert_array_equal(plate["clip_counts"], data["counts"])
    np.testing.assert_array_equal(plate["preferred"], data["preferred"])
    for t in (3., 6.53, 10., 16.5, 23.4):
        f = frame(shot, t)
        f.blender = True
        theta = sample_clip(plate, t-origin)[0]
        with patch.object(f,"wheel", wraps=f.wheel) as wheel, patch.object(f,"dot") as dots:
            s1_hook.draw(f)
        center, radius = wheel.call_args.args[:2]
        assert 160 <= radius <= 180
        marker = center + radius*unit(theta)
        assert any(np.allclose(c.args[0], marker) and c.args[2] == hd(theta)
                   and c.args[1] >= 10 for c in dots.call_args_list)

slice_start, point_start, colour_start = [p.start for p in caption_parts(shot.timing.captions[2])]
width = float(data["bin_s"])
centers = []
for k in range(ceil((slice_start+.3-origin)/width), int((point_start-origin)/width)):
    # Sample precisely at each six-frame boundary to catch floating-point
    # rounding that can leave the preceding column lit for an extra frame.
    f = frame(shot, round((origin+k*width)*FPS)/FPS)
    f.blender = True
    with patch.object(f,"rect", wraps=f.rect) as rects:
        s1_hook.draw(f)
    cells = [(box, ink) for call in rects.call_args_list for box, ink in [call.args[:2]]
             if 0 < box[2]-box[0] <= 20 and 0 < box[3]-box[1] <= 20]
    assert len(cells) == 25 * 31
    bracket, = [call.args[0] for call in rects.call_args_list if call.args[1] == ACCENT
                and call.args[0][3] - call.args[0][1] > 400]
    centers.append((bracket[0]+bracket[2])/2)
    column = sorted((box[1], ink) for box,ink in cells
                    if bracket[0] < (box[0]+box[2])/2 < bracket[2])
    assert len(column) == 31
    for (y, ink), row in zip(column, np.argsort(data["preferred"]), strict=True):
        if data["counts"][k,row]:
            assert ink == hd(data["preferred"][row])
assert np.allclose(np.diff(centers), 20.)
f = frame(shot, colour_start-.15)
f.blender = True
with patch.object(f,"dot") as dots:
    s1_hook.draw(f)
assert any(c.args[1] > 14 for c in dots.call_args_list)
""")


def test_sleep_replaces_every_part_of_the_question_panels(check_video_scene):
    check_video_scene("""
from video.scenes.s2_question import draw, _sleep
shot = shots[1]
start, stop = shot.timing.local(4)
for part in (.14, .50, .80, 1.):
    t = start + part*(stop-start)
    full, vignette = frame(shot,t), frame(shot,t)
    draw(full)
    _sleep(vignette, 1.)
    np.testing.assert_array_equal(full.pixels, vignette.pixels)
""")


def test_hook_colour_returns_and_waiting_panels_preview_the_right_cloud(check_video_scene):
    check_video_scene("""
from video.scenes import s1_hook, s2_question
from video.build import _plan, _frame, load_script
shot = _plan(load_script(), ["s1_hook"], False, False)[0][0]
if shot.blender:
    for seconds in (12.9, 14., 15.6, 16.5):
        f = _frame(shot, round(seconds*FPS), data, values)
        panels = f.pixels[130:930, :, :3]
        assert np.ptp(panels[:,80:440], axis=2).max() > 80
        chroma = np.ptp(panels[:,480:1240], axis=2)
        assert (chroma.max() > 60) == (seconds > 16), (seconds, chroma.max())
for seconds, coloured in ((20., True), (21.5, False), (23.1, True)):
    f = frame(shots[0], seconds)
    s1_hook.draw(f)
    assert bool(np.ptp(f.pixels[14:90, 9:123, :3], axis=2).max() > 60) == coloured
f = frame(shots[1], shots[1].timing.local(1)[0]+1.)
with patch.object(s2_question, "_cloud", wraps=s2_question._cloud) as clouds:
    s2_question.draw(f)
assert len(clouds.call_args_list) == 3
for call, center, size in zip(clouds.call_args_list[1:], [(987,420), (1560,578)],
                              [91., .49*230], strict=True):
    np.testing.assert_allclose(call.args[1], center)
    assert call.args[2] == size and 0 < call.args[3] < .35
""")


def test_schematic_code_never_leaves_the_stage(check_video_scene):
    """A real held-out code and the model remain even behind the decision rule."""
    check_video_scene("""
from video.scenes.s3_approach import draw
shot = shots[2]
for i in range(0, shot.count, FPS//3):
    f = frame(shot, i/FPS)
    with patch.object(f, "points") as points:
        draw(f)
    assert 1 in f.shown, (i, f.shown)
    assert any(call.args[0].shape == (len(data["theta0"]),2)
               for call in points.call_args_list), i
""")


def test_paired_whisker_and_margin_read_back_from_graphic(check_video_scene):
    check_video_scene("""
from video.scenes.s7_labels import draw
shot = shots[6]
a,b = shot.timing.local(1)
f = frame(shot, a + .97*(b-a))
with patch.object(f, "line", wraps=f.line) as lines:
    draw(f)
lo, hi, ink = next(c.args[:3] for c in lines.call_args_list
                   if c.args[2] == TEXT and c.args[0][1] == c.args[1][1])
margin, = [p[0] for c in lines.call_args_list for p,q,color in [c.args[:3]]
           if color == ACCENT and p[0] == q[0] and p[1] < lo[1] < q[1] and p[0] > 900]
ticks = {int(t.strip("°")): (x+r)/2 for (x,y,r,b),t in f.boxes
         if x > 800 and y > lo[1] and t.endswith("°")}
assert lo[0] < margin < hi[0]
np.testing.assert_allclose(margin, ticks[5], atol=2)
recovered = (np.array([lo[0],hi[0]]) - ticks[0]) * 10 / (ticks[10]-ticks[0])
np.testing.assert_allclose(recovered, data["benefit"][1:], atol=.04)
""")


def test_measured_benefits_precede_each_link(check_video_scene):
    check_video_scene("""
from video.style import GOOD
from video.scenes.s8_decoy import draw
labels = [f"{value:.1f}°" for value in data["titration"][:4,2]]
shot = shots[7]
for i,phase,count in [(2,.9,0), (3,.2,0), (3,.32,1), (3,.59,1), (3,.63,2),
                      (3,.72,2), (3,.75,3), (3,.86,3), (3,.89,4), (4,.8,4)]:
    start, stop = shot.timing.local(i)
    f = frame(shot, start + phase*(stop-start))
    with patch.object(f, "line", wraps=f.line) as lines:
        draw(f)
    shown = [text for box,text in f.boxes]
    assert [label in shown for label in labels] == [j < count for j in range(4)], shown
    traces = [(p,q) for call in lines.call_args_list for p,q,c in [call.args[:3]]
              if c == GOOD and p[0] != q[0] and p[1] != q[1]]
    assert len(traces) == max(0, count - 1), (phase, traces)
    if i >= 3:
        assert "decoy copies" in shown and "benefit of labels (°)" in shown
""")


@pytest.mark.parametrize("name, size", [
    ("31 neurons", 38), ("ruler", 38), ("second animal", 40), ("learned ring", 38),
])
def test_delivered_blender_text_preserves_anchors_and_ink(name, size):
    from dataclasses import replace
    from PIL import Image, ImageChops
    from video.blender.labels import Label, _mask, draw_labels
    from video.compose import delivery_label, finish_tags
    from video.style import BACKGROUND, TEXT_DIM

    width, height = _mask(name, size).size
    tag = Label(name, (460, 271), (320, 532, 320 + width, 532 + height),
                size, TEXT_DIM, 1., False)
    new = delivery_label(tag)
    assert new == replace(tag, size=new.size, box=new.box)
    assert new.size >= size and new.box[3] - new.box[1] >= 34
    for i in (0, 1):
        assert abs(sum(new.box[i::2]) - sum(tag.box[i::2])) <= 1
    raw = Image.new("RGB", (1920, 1080), BACKGROUND)
    image = raw.copy()
    draw_labels(image, [tag])
    original = image.tobytes()
    output, labels = finish_tags(image, raw, [tag])
    assert image.tobytes() == original
    assert labels == [new]
    assert ImageChops.difference(output, raw).getbbox() == new.box
    if height >= 34:
        assert output.tobytes() == original
    else:
        assert output.tobytes() != original
        raw.putpixel(new.box[:2], (255, 255, 255))
        with pytest.raises(ValueError, match="geometry"):
            finish_tags(image, raw, [tag])


def test_real_blender_tags_in_composite_meet_ink_floor(check_video_scene):
    check_video_scene("""
from PIL import Image
from video.build import _frame, CACHE
from video.blender.labels import labels_for_frame
from video.timing import ROOT
backed, _ = _plan(load_script(), [], False, False)
if (CACHE / "blender/data3d.npz").is_file():
    with np.load(CACHE / "blender/data3d.npz", allow_pickle=False) as archive:
        raw_data = dict(archive)
    for number, time in ((1,10), (6,45), (9,2), (9,16), (9,20)):
        shot = backed[number-1]
        if shot.blender is None:
            continue
        i = time * FPS
        f = _frame(shot, i, data, values)
        assert f.stage_labels <= 8
        assert not f.resized_tags, f.resized_tags
        with Image.open(shot.blender / "raw" / f"frame_{i:05d}.png") as source:
            raw = np.asarray(source.convert("RGB"))
        pixels = f.pixels[:,:,2::-1]
        tags = labels_for_frame(shot.timing, i, raw_data)
        assert tags
        for tag in tags:
            x,y,r,b = tag.box
            view = np.s_[y-8:b+8, x-40:r+40]
            change = np.any(pixels[view] != raw[view], axis=2)
            rows = np.flatnonzero(change.any(axis=1))
            assert rows.size and rows[-1] - rows[0] + 1 >= 34, (tag, rows)
""")


def test_blender_overlay_uses_reserved_areas_and_ticks_clear_text(check_video_scene):
    """Check every painted pixel against the reserved space on a black frame."""
    check_video_scene("""
from importlib import import_module
from PIL import Image
from video.build import HERO
from video.style import HEIGHT, TEXT_COLUMN, WIDTH

left, top, right, bottom = TEXT_COLUMN
blank = Image.new("RGB", (WIDTH, HEIGHT))
probe = Frame(shots[5].timing, 0., data, ["AE"], values, {}, 1., blank)
try:
    probe.item(0, 900, 515, 50)
except ValueError as error:
    assert "column" in str(error)
else:
    raise AssertionError("Blender stage text escaped the overlay column")
for shot in shots:
    s = shot.timing
    if s.id not in HERO:
        continue
    draw = import_module("video.scenes." + s.id).draw
    for i, cap in enumerate(s.captions):
        start, stop = s.local(i)
        for t in [start + .9 * (stop - start), stop + .05]:
            f = Frame(s, t, data, shot.items, values, shot.meta, 1., blank)
            with patch.object(f, "line", wraps=f.line) as lines:
                draw(f)
            x0 = left
            if s.id == "s9_outlook" and t >= s.local(4)[0]:
                assert 3 in f.shown
                x0 = 720
            if s.id == "s1_hook":
                assert all(text == "0°" for box, text in f.boxes)
            for (x,y,r,b), line in f.boxes:
                assert x0 <= x and r <= right and top <= y and b <= bottom, (t, line)
            if s.id == "s6_main":
                for call in lines.call_args_list:
                    p, q, color = call.args[:3]
                    if color != ACCENT or p[0] != q[0] or q[1] <= p[1]:
                        continue
                    assert all(not (x <= p[0] <= r and b >= p[1] and y <= q[1])
                               for (x,y,r,b),_ in f.boxes), (p,q,f.boxes)
            f.pixels[top:bottom, x0:right, :3] = 0
            assert not np.any(f.pixels[:,:,:3]), (s.id, t)
""")


def test_main_comparison_uses_two_bar_tips_and_a_reference_tick(check_video_scene):
    check_video_scene("""
from video.scenes.s6_main import _gaps
from video.style import ARM, GOOD
shot = shots[5]
start, stop = shot.timing.local(1)
f = frame(shot, start + .85*(stop-start))
with patch.object(f, "line", wraps=f.line) as lines, patch.object(f,"rect",wraps=f.rect) as bars:
    _gaps(f)
fills = {c.args[1]: c.args[0] for c in bars.call_args_list
         if c.args[1] in (GOOD, ARM["sup"], ARM["bayes"])}
assert set(fills) == {GOOD, ARM["sup"]}
grae, sup = fills[GOOD], fills[ARM["sup"]]
assert grae[0] == sup[0]
scale = (grae[2]-grae[0])/float(values["graeKnn"])
np.testing.assert_allclose((sup[2]-sup[0])/scale, float(values["supervisedKnn"]))
bracket, = [c.args[:2] for c in lines.call_args_list if c.args[2] == ACCENT
            and c.args[0][1] == c.args[1][1] and c.args[4] == 1.]
assert [p[0] for p in bracket] == [sup[2], grae[2]]
assert f"{values['GI']}°" in [t for b,t in f.boxes]
ticks = [c.args[:2] for c in lines.call_args_list if c.args[2] == ARM["bayes"]]
assert len(ticks) == 2
for (p,q), box in zip(ticks, (grae, sup), strict=True):
    assert p[0] == q[0] and p[1] < box[1] < box[3] < q[1]
    np.testing.assert_allclose((p[0]-box[0])/scale, float(values["bayes"]))
""")


def test_main_result_keeps_fold_positions_and_extents(check_video_scene):
    check_video_scene("""
from video.scenes.s6_main import _gaps
from video.style import GOOD, BAD
shot = shots[5]
for i, phase, count in [(3,.99,0), (4,.02,0), (4,.83,5), (5,.96,5)]:
    a,b = shot.timing.local(i)
    f = frame(shot, a + (b-a)*phase)
    with patch.object(f,"dot",wraps=f.dot) as dots:
        _gaps(f)
    markers = [(c.args[0],c.args[2]) for c in dots.call_args_list
               if c.args[2] in (GOOD,BAD) and c.args[1] == 10 and c.args[3] > 0]
    assert len(markers) == count, (i,markers)
    if count:
        ticks = {int(t.strip("°")):(l+r)*.5 for (l,_,r,_),t in f.boxes
                 if t.strip("°").isdigit()}
        x0, x1 = ticks[0], ticks[max(ticks)]
        recovered = np.array([p[0]-x0 for p,_ in markers]) * max(ticks)/(x1-x0)
        np.testing.assert_allclose(recovered, data["gm_folds"], atol=.08)
        assert [c == GOOD for p,c in markers] == list(data["gm_folds"] < data["margin_deg"])
""")


@pytest.fixture(scope="module")
def check_video_scene(video_python):
    """Run drawing checks in the video runtime without writing any frames."""
    if not all(p.is_file() for p in (ROOT / "video/cache/data.npz",
                                    ROOT / "video/cache/audio/durations.json")):
        pytest.skip("Needs the video data and timing caches")

    def check(code):
        subprocess.run([video_python, "-c", """
from math import ceil
from unittest.mock import patch
import numpy as np
from video.build import _inputs, _plan, load_script
from video.overlay import Frame
from video.style import ACCENT, TEXT, PANEL
from video.timing import FPS
shots, _ = _plan(load_script(), [], False, True)
data, values = _inputs()

def frame(shot, t):
    return Frame(shot.timing, t, data, shot.items, values, shot.meta, .1, None)
""" + code], cwd=ROOT, check=True)

    return check


def test_training_motion_and_callouts_on_every_frame(check_video_scene):
    check_video_scene("""
from video.scenes.s4_codes import draw
shot = shots[3]
start, end = np.array([shot.timing.local(i) for i in range(3)]).T
sectors = np.rint(data["theta0"] * 12 / (2*np.pi)) % 12
# Count only movement visible while the caption is actually on screen.
spans = [(ceil(a*FPS), ceil(b*FPS)-1) for a,b in zip(start[1:],end[1:])]
edges = {i for span in spans for i in span}
positions = {}
for i in range(shot.count):
    t = i / FPS
    f = frame(shot, t)
    with patch.object(f, "points") as clouds, patch.object(f, "dot") as dots, \\
            patch.object(f, "line") as lines:
        draw(f)
    counter, = [text for _,text in f.boxes if text.startswith("step")]
    if t <= start[0]:
        assert counter == "step 0 / 650"
    for stop, next_start, value in zip(end, [*start[1:], shot.timing.duration], (60,150,650)):
        if stop <= t < next_start:
            assert counter == f"step {value} / 650", (t, counter)
    ae, grae = [c.args[0] for c in clouds.call_args_list]
    if i in edges:
        positions[i] = np.vstack([ae, grae])
    marks = [(c.args[0],c.args[1]) for c in dots.call_args_list if c.args[2] == TEXT]
    assert len(marks) == int(t >= start[1]) + 2 * int(t >= start[2])
    if t >= start[1]:
        # Both branches at the crossing must be well inside the white ring.
        p, r = marks[0]
        near = np.linalg.norm(ae - p, axis=1) < r - 10
        assert all(np.count_nonzero(near & (sectors == k)) >= 5 for k in (0,4))
    if t >= start[2]:
        for p, r in marks[1:]:
            assert 14 <= r <= 46
            assert np.linalg.norm(grae - p, axis=1).min() > r + 4.9 + 5
        assert abs(abs(marks[1][1] - marks[2][1]) - 16.) < 1e-6
        assert not any(c.args[2] == TEXT and c.args[0][0] > 1100
                       for c in lines.call_args_list)
for first,last in spans:
    delta = positions[last] - positions[first]
    assert np.median(np.linalg.norm(delta, axis=1)) > 30
""")


def test_persistence_bars_clear_the_ring_during_card_shrink(check_video_scene):
    check_video_scene("""
from video.scenes.s5_challenges import _ratios
shot = shots[4]
start, end = shot.timing.local(4)
for i in range(ceil(start * FPS), ceil((start + .13 * (end-start)) * FPS)):
    f = frame(shot, i / FPS)
    with patch.object(f, "points") as cloud, patch.object(f, "rect") as rects:
        _ratios(f, 80., (1760 - 70) / 3, f.cue(4,.024,.112), 0.)
    points, _, r = cloud.call_args.args[:3]
    right, bottom = points.max(axis=0) + r
    for call in rects.call_args_list:
        if call.args[3] > 0:
            x, y, _, _ = call.args[0]
            assert x > right + 5 or y > bottom + 5, (i, x, y, right, bottom)
""")


def test_failure_icons_are_still_between_hops(check_video_scene):
    check_video_scene("""
from video.scenes.s5_challenges import _failures
shot = shots[4]
start, end = shot.timing.local(4)
from video.compose import caption_parts
pilot = caption_parts(shot.timing.captions[4])[2].start - shot.timing.start
onset = (pilot - start) / (end - start)
windows = ((.235,.263), (.311,.339), (.421,.449), (onset,onset+.03))
times = np.arange(ceil(start*FPS), shot.count) / FPS
heights = np.full((len(times),4), np.nan)
for j,t in enumerate(times):
    f = frame(shot,t)
    _failures(f)
    for i, (a,b) in enumerate(windows):
        if t < f.at(4,a):
            assert i+4 not in f.shown
        if t >= f.at(4,b):
            assert i+4 in f.shown
        for box, line in f.boxes:
            if shot.items[i+4].startswith(line + " "):
                heights[j,i] = box[1]
starts = [np.flatnonzero(np.isfinite(row))[0] for row in heights.T]
for i, (a,b) in enumerate(zip(starts, starts[1:]+[len(times)])):
    assert np.mean(np.diff(heights[a:b,i]) == 0) >= .70, (i,heights[a:b,i])
""")


def test_scatter_axes_change_only_during_measured_holds(check_video_scene):
    check_video_scene("""
from video.scenes.s8_decoy import _dose, _chart, HEAD
shot = shots[7]
start, stop = shot.timing.local(2)
fixed_axes = {}
for i in range(ceil(start*FPS), ceil(shot.timing.local(3)[0]*FPS)):
    f = frame(shot,i/FPS)
    with patch("video.scenes.s8_decoy._codes") as codes:
        _dose(f)
    _,j,u = codes.call_args.args
    motion = sum(f.cue(2,a,b) for a,b in ((.08,.19),(.29,.40),(.50,.61)))
    assert abs(j+u-motion) < 1e-9
    axes = [(box, int(t)) for box,t in f.boxes if t.isdigit() and box[3] < 800]
    ticks = [v for box,v in axes if box[1] < 731 < box[3]]
    assert ticks == [v for box,v in axes if box[2] < 190], (i, axes)
    if 0 < u < 1:
        assert axes == fixed_axes.setdefault(j, axes), (i, j, axes)
    if f.phase(2) <= .41:
        assert ticks == list(range(0,101,20)), (i,ticks)
    elif .49 <= f.phase(2) <= .62:
        assert ticks == list(range(20,61,10)), (i,ticks)
    elif f.phase(2) >= .71:
        assert ticks == list(range(30,51,5)), (i,ticks)
    if motion < 3:
        assert 3 not in f.shown
    if f.phase(2) >= .78:
        assert 3 in f.shown
assert set(fixed_axes) == {0, 1, 2}
start, stop = shot.timing.local(1)
radii = []
for phase in (.1, .3, .45, .6):
    f = frame(shot, start + phase*(stop-start))
    with patch.object(f, "dot") as dots, patch.object(f, "rect") as rects:
        _chart(f)
    rect, = [c.args[0] for c in rects.call_args_list if c.args[1] == HEAD and c.args[2] == 3]
    assert rect[2]-rect[0] == rect[3]-rect[1] == 36
    rings = [c.args[1] for c in dots.call_args_list if c.args[2] == ACCENT]
    if phase < .5:
        assert len(rings) == 1
        radii.extend(rings)
    else:
        assert not rings
assert np.all(np.diff(radii)>0)
""")


def test_decoy_highlight_identifies_the_paired_display_fit(check_video_scene):
    check_video_scene("""
from video.scenes.s8_decoy import _dose, DECOY
from video.timing import ROOT
shot = shots[7]
start, end = shot.timing.local(2)
key = (0, int(data["seed"]))
with np.load(ROOT / "results/full/h4_predictions.npz") as pred:
    np.testing.assert_array_equal(data["decoy_train_idx"], pred[f"f0_s{key[1]}_train_idx"])
    good = np.isfinite(pred["f0_theta_lag"])
    np.testing.assert_array_equal(data["decoy_test_idx"], pred["f0_test_idx"][good])
row, = np.flatnonzero((data["fit_keys"] == key).all(axis=1))
assert data["following"][-1, row]
for phase in (.52, .60, .81, .98):
    f = frame(shot, start + phase*(end-start))
    with patch.object(f, "dot", wraps=f.dot) as dots:
        _dose(f)
    points = [c.args[0] for c in dots.call_args_list if c.args[1] == 6.5]
    marked, = [c.args[0] for c in dots.call_args_list if c.args[2] == TEXT
               and c.args[0][1] < 700]
    np.testing.assert_allclose(marked, points[row])
""")


def test_dots_are_drawn_at_measured_angles_on_the_correct_side(video_python):
    """Recover the data from drawn coordinates using the diagonal as a scale."""
    subprocess.run([video_python, "-c", """
from unittest.mock import Mock
import numpy as np
from video.scenes.observations import observations
from video.scenes.s8_decoy import _scatter, DECOY, HEAD
from video.style import TEXT

d = observations([0, 16, 24, 31], 12)
f = Mock(d=d)
f.cue.return_value = 1.
_scatter(f, 2, 1.)
(p,q), = [call.args[:2] for call in f.line.call_args_list
          if call.args[2] == TEXT and call.args[0][0] != call.args[1][0]]
dots = [(call.args[0], call.args[2]) for call in f.dot.call_args_list
        if call.args[2] in (DECOY, HEAD)]
assert len(dots) == 20
coords = np.array([pos for pos,_ in dots])
below = coords[:,1] > p[1] + (coords[:,0] - p[0]) * (q[1]-p[1]) / (q[0]-p[0])
np.testing.assert_array_equal(below, [col == DECOY for _,col in dots])
assert below.sum() == 12
np.testing.assert_allclose(30 + (coords - p) / (np.array(q)-p) * 20,
                           d["fit_errors"][-1], rtol=0, atol=1e-10)
dist = np.linalg.norm(coords[:,None] - coords[None,:], axis=2)
assert dist[np.triu_indices(len(dots), 1)].min() > 12
"""], cwd=ROOT, check=True)


def test_timeline_guard_positions_match_real_window_assignments(video_python):
    """Read the drawn rectangles back as time intervals on the session clock."""
    from tgml.config import load_config
    from tgml.data import load_session
    from tgml.splits import make_folds

    cfg = load_config()
    source, split = cfg["data"], cfg["splits"]
    if not ((ROOT / source["nwb_path"]).is_file() and (ROOT / "video/cache/data.npz").is_file()):
        pytest.skip("Requires the recording and display arrays")
    session = load_session(source["nwb_path"], source["bin_s"], source["min_tracking_samples"])
    folds = make_folds(session.t, split["n_blocks"], split["guard_s"],
                       session.wake_start, session.wake_stop)
    drawn = subprocess.check_output([video_python, "-c", """
from unittest.mock import Mock
import json
import numpy as np
from video.scenes.s5_challenges import _timeline, _ROLES
from video.style import ACCENT
with np.load('video/cache/data.npz') as archive:
    frame = Mock(d=dict(archive))
roles = [*_ROLES, ACCENT]
_timeline(frame, 0, frame.d["edges"][-1], 0, len(frame.d["roles"]), 0)
print(json.dumps([(list(call.args[0]), roles.index(call.args[1]))
                  for call in frame.rect.call_args_list]))
"""], cwd=ROOT, text=True)
    elapsed = session.t - session.wake_start
    rectangles = json.loads(drawn)
    for fold in folds:
        role = np.full(len(elapsed), -1)
        for (start, row, end, _), color in rectangles:
            if row == fold.k:
                if color == 3:
                    assert end - start == pytest.approx(split["guard_s"])
                role[(elapsed >= start) & (elapsed < end)] = color
        for color, expected in enumerate((fold.train_idx, fold.val_idx, fold.test_idx)):
            np.testing.assert_array_equal(np.flatnonzero(role == color), expected)


def test_review_disposition_covers_the_entire_handoff():
    from video.build import _findings

    rows = [row.split(" | ") for row in _findings() if row.startswith("F") and row[1].isdigit()]
    assert [row[0] for row in rows] == [f"F{i}" for i in range(1, 55)]
    assert all(len(row) == 3 and row[2] and row[1] in {"fixed", "B28"} for row in rows)
    assert {row[0] for row in rows if row[1] == "B28"} == {
        "F3", "F4", "F5", "F19", "F20", "F30", "F34", "F38", "F49", "F51", "F52"
    }
    assert "## Review round 2" in _findings()
    rows = [row.split(" | ") for row in _findings() if row.startswith("G") and row[1].isdigit()]
    assert [row[0] for row in rows] == [f"G{i}" for i in range(1, 45)]
    for name, status, detail in rows:
        if name in {"G3", "G18", "G19", "G23", "G38"}:
            assert status == "B30"
        elif name in {"G6", "G8", "G10", "G13", "G35"}:
            assert status == "not in this round"
        else:
            assert status == "fixed"
        assert detail


def test_current_build_report_distinguishes_examples_from_results(tmp_path, monkeypatch):
    from video import build

    if not (ROOT / "video/cache/audio/durations.json").is_file():
        pytest.skip("Requires the current speech timeline")
    shots, cut = build._plan(load_script(), ["s3_approach"], False, True)
    archive = tmp_path / "data.npz"
    archive.with_suffix(".json").write_text("{}")
    monkeypatch.setattr(build, "DATA", archive)
    records = {"s3_approach": dict(seconds=8., cached=False, items=15,
                                  max_labels=8, min_ink=34, resized_tags=[])}
    checks = dict(duration_s=cut[-1].end, audio_kbps=192, captions=7, max_lag_s=.0001,
                  display_cues=10, review_frames=25)
    build._report(tmp_path, shots, cut, records, checks, 12.)
    report = (tmp_path / "BUILD_REPORT.md").read_text().split("<details>")[0]
    assert "af_heart" in report and "1.08" in report
    assert "Peak labels" in report and "Min ink" in report
    assert "resized_tags = []" in report
    assert " | 8 | 34 | " in report
    assert "model schematic" in report and "PHATE" in report
    assert "illustrative" in report and "held-out" in report
    assert "two enlarged views" not in report


def test_cache_separates_script_and_picture_inputs(monkeypatch, tmp_path):
    from copy import deepcopy
    from dataclasses import replace
    from video.build import _key, _plan

    from video.timing import schedule

    script = load_script()
    fake = {"scenes": {
        chapter["id"]: [{"text": line, "file": "unused.wav", "seconds": 2., "index": i}
                        for i, line in enumerate(chapter["narration"])]
        for chapter in script["scenes"]
    }}
    monkeypatch.setattr("video.build.schedule", lambda s: schedule(s, fake))
    predictions = tmp_path / "h2_predictions.npz"
    predictions.write_bytes(b"source A")
    monkeypatch.setattr("video.build.PREDICTIONS", predictions)
    changed = deepcopy(script)
    changed["scenes"][1]["heading"] += "?"
    original, _ = _plan(script, [], False, True)
    revised, _ = _plan(changed, [], False, True)
    assert [s.timing.id for s, t in zip(original, revised, strict=True)
            if _key(s, "data") != _key(t, "data")] == ["s2_question"]
    shot = original[0]
    assert _key(shot, "data") != _key(shot, "replacement")
    assert _key(shot, "data") != _key(replace(shot, count=shot.count + 1), "data")
    before = [_key(shot, "data") for shot in original]
    predictions.write_bytes(b"source B")
    assert [shot.timing.id for key, shot in zip(before, original, strict=True)
            if _key(shot, "data") != key] == ["s3_approach"]


def test_interval_markers_use_measured_endpoints_only(video_python):
    """A falling fill is illustrative. It must not invent intermediate CIs."""
    subprocess.run([video_python, "-c", """
from unittest.mock import Mock
import numpy as np
from video.scenes.s6_main import _bar
from video.style import GOOD, TEXT_COLUMN
frame = Mock(d={"margin_deg": 5.})
row = np.array([.4, .2, .7])
_bar(frame, 500, row, 100., .5, GOOD, initial=6.)
frame.dot.assert_not_called()
frame.line.assert_not_called()  # no CI until the measured endpoint
_bar(frame, 500, row, 100., 1., GOOD, initial=6.)
x = TEXT_COLUMN[0] + 30
assert frame.dot.call_args.args[0] == (x + 40, 500)
assert frame.line.call_args_list[-3].args[:2] == ((x + 20, 500), (x + 70, 500))
"""], cwd=ROOT, check=True)


def test_dose_and_gap_source_rows():
    archive = ROOT / "video/cache/data.npz"
    if not archive.is_file():
        pytest.skip("Local display data absent")
    results = ROOT / "results/full"
    gaps = json.loads((results / "h2_gaps.json").read_text())["grae"]
    doses = json.loads((results / "h4_titration.json").read_text())["doses"]
    scores = json.loads((results / "h3_budget.json").read_text())["scores"]
    control = json.loads((results / "h5_symmetry.json").read_text())
    with np.load(archive) as data:
        by_fold = gaps["G_M"]["by_fold"]
        np.testing.assert_allclose(data["gm_folds"], [
            by_fold[str(i)] for i in range(len(by_fold))
        ])
        np.testing.assert_allclose(data["gaps"], [
            [gaps[name][col] for col in ("diff", "lo", "hi")]
            for name in ("G_I", "G_O", "G_M")
        ])
        surrogate = control["grae_metric_gap_deg"]["natural"]["surrogate"]
        np.testing.assert_allclose(data["sur_gap"], [
            surrogate[col] for col in ("diff", "lo", "hi")
        ])
        for i, (arm, readout) in enumerate(
                (("sup", "head"), ("hybrid", "head"), ("grae", "rigid"))):
            rows = sorted((r for r in scores if (r["model"], r["readout"]) == (arm, readout)),
                          key=lambda r: r["n_labels"])
            np.testing.assert_array_equal(data["budgets"], [r["n_labels"] for r in rows])
            np.testing.assert_allclose(data["budget"][i], [
                [r[f] for f in ("sb_mae_deg", "lo_deg", "hi_deg")] for r in rows
            ])
        by_name = {row["operation"]: row for row in doses}
        operations = ["baseline", *(f"decoy_{k}" for k in data["doses"][1:]),
                      "untuned", "scrambled"]
        np.testing.assert_allclose(data["titration"], [
            [by_name[op][col] for col in ("k", "rho", "B_deg", "B_lo_deg", "B_hi_deg")]
            for op in operations
        ])


def test_stationary_stage_is_rejected_except_for_the_end_card(scene):
    """Changing captions and the top progress bar must not mask frozen pictures."""
    from dataclasses import replace
    from video.compose import _check_motion

    # A bright marker that returns to its starting point within four seconds
    # still counts as motion. A cut to a new chapter cannot mask a long hold.
    frames = np.zeros((32, 12, 12), dtype=np.uint8)
    frames[1::2, 3:8, 3:8] = 180
    chapter = replace(scene, start=0., end=8.)
    _check_motion([chapter], frames, 4)
    frames[12:] = frames[12]
    with pytest.raises(ValueError, match="sample"):
        _check_motion([chapter], frames, 4)
    card = replace(chapter, id="s9_outlook",
                   captions=(replace(scene.captions[-1], start=3., end=5.),))
    _check_motion([card], frames, 4)
    late = replace(card, captions=(replace(card.captions[-1], start=7.5, end=7.8),))
    with pytest.raises(ValueError, match="s9_outlook"):
        _check_motion([late], frames, 4)


def test_cache_separates_blender_and_fallback_movies(scene, tmp_path, monkeypatch):
    from dataclasses import replace
    from video.build import Shot

    monkeypatch.setattr("video.build.CACHE", tmp_path)
    shot = Shot(scene, {}, {}, [], 0, 9, 30, scene.n_frames, None)
    assert shot.movie != replace(shot, blender=tmp_path).movie
    assert shot.movie != replace(shot, fps=15).movie
    assert shot.movie != replace(shot, count=shot.count + 1).movie


def test_pca_transition_and_near_coincident_unit_bars(video_python):
    """The same PCA fit must keep its handedness across the first scene cut."""
    subprocess.run([video_python, "-c", """
import numpy as np
from video.scenes.rings import hook_view
from video.scenes.s1_hook import _bar_tracks
origin, *axes = hook_view(np.vstack([np.zeros(3), np.eye(3)]), 0.)
directions = np.array(axes) - origin
np.testing.assert_allclose(directions.T @ directions, np.eye(2) * 74**2, atol=1e-10)
pivot = np.array([.55 - 1.1 * .28 + .9 * .28**2, -.27 + 1.9 * .28])
np.testing.assert_allclose(origin + 74*pivot, [660, 530 - 38])
assert np.linalg.det(directions[:2]) < 0  # PC2 is up on the screen
theta = np.array([.001, 2*np.pi - .001, .03, np.pi])
counts = np.array([[2, 0, 11, 3], [0, 5, 0, 1]])
base, scale = _bar_tracks(theta, counts)
tips = base + counts.max(0) * scale
assert np.all(base > 0) and np.all(tips <= 1.)
assert np.all(tips[:2] < base[1:3])
assert base[0] == base[3]
"""], cwd=ROOT, check=True)
