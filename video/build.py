"""Render chapter-local picture caches and assemble the course video."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from video import compose
from video.make_data import PREDICTIONS, arm_codes
from video.scenes.values import resolve, storyboard_values
from video.timing import FPS, ROOT, SceneTiming, load_script, schedule

VIDEO = ROOT / "video"
CACHE = VIDEO / "cache"
DATA = CACHE / "data.npz"
HERO = {"s1_hook", "s6_main", "s9_outlook"}
RINGS = HERO | {"s2_question"}
# The opening scene carries the larger tracked key in its own drawing.
COLOURED = (RINGS - {"s1_hook"}) | {"s3_approach", "s4_codes", "s8_decoy"}


def accepts_footage(scene: SceneTiming, path: Path) -> bool:
    """Require a complete Blender render for this exact scene timeline."""
    try:
        meta = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    return (isinstance(meta, dict) and meta.get("complete") is True
            and meta.get("n_frames") == scene.n_frames and meta.get("timing_key") == scene.key)


def rebase(scenes: list[SceneTiming]) -> list[SceneTiming]:
    """Concatenate selected scenes, retaining their local caption offsets."""
    cut = []
    start = 0.
    for scene in scenes:
        shift = start - scene.start
        caps = tuple(replace(c, start=c.start + shift, end=c.end + shift)
                     for c in scene.captions)
        cut.append(replace(scene, start=start, end=start + scene.duration, captions=caps))
        start = cut[-1].end
    return cut


@dataclass(frozen=True)
class Shot:
    """One cacheable scene. Source and selected-cut frame bounds can differ."""
    timing: SceneTiming
    entry: dict
    meta: dict
    items: list[str]
    index: int
    total: int
    fps: int
    count: int
    blender: Path | None

    @property
    def folder(self) -> Path:
        return CACHE / "render" / ("full" if self.fps == FPS else "draft")

    @property
    def movie(self) -> Path:
        """Keep forced 2-D previews separate from the Blender-backed cut."""
        suffix = "_blender" if self.blender else ""
        return self.folder / f"{self.timing.id}_{self.count}{suffix}.mp4"


def _footage(scene: SceneTiming, disabled: bool) -> Path | None:
    if scene.id not in HERO or disabled:
        return None
    folder = CACHE / "blender" / scene.id
    if accepts_footage(scene, folder / "meta.json") and all(
        (folder / f"frame_{i:05d}.png").is_file() for i in range(scene.n_frames)
    ):
        return folder
    print(f"WARNING {scene.id}: no complete matching Blender footage. Using 2-D.", flush=True)
    return None


def _plan(script, selected, draft, disabled):
    timeline = schedule(script)
    names = [s.id for s in timeline]
    if selected and (len(set(selected)) != len(selected) or set(selected) - set(names)):
        raise ValueError(f"Specify distinct scene IDs from {', '.join(names)}")
    originals = [s for s in timeline if not selected or s.id in selected]
    cut = rebase(originals) if selected else originals
    fps = FPS // 2 if draft else FPS
    values = storyboard_values()
    shots = []
    for scene, part in zip(originals, cut, strict=True):
        i = names.index(scene.id)
        entry = script["scenes"][i]
        items = [resolve(s, values, script["meta"]) for s in entry["on_screen"]]
        count = round(part.end * fps) - round(part.start * fps)
        shots.append(Shot(scene, entry, script["meta"], items, i, len(names), fps,
                          count, _footage(scene, disabled)))
    return shots, cut


def _digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _key(shot: Shot, data_hash: str) -> str:
    name = shot.timing.id
    shared = ["overlay.py", "style.py", "timing.py", "requirements-video.txt",
              "scenes/values.py", f"scenes/{name}.py"]
    if name in RINGS or name == "s5_challenges":
        shared.append("scenes/rings.py")
    if name == "s9_outlook":
        shared.append("scenes/s2_question.py")
    if name in {"s7_labels", "s8_decoy"}:
        shared.append("scenes/observations.py")
    sources = [_digest(VIDEO / filename) for filename in shared]
    if name == "s3_approach":
        sources.extend((_digest(PREDICTIONS), _digest(VIDEO / "make_data.py")))
    if name in {"s7_labels", "s8_decoy"}:
        result = "h3_budget" if name == "s7_labels" else "h4_titration"
        sources.append(_digest(ROOT / f"results/full/{result}.json"))
    if name == "s5_challenges":
        values = storyboard_values()
        sources.extend(values[k] for k in ("loopFnull", "loopUnull"))
    if name == "s6_main":
        sources.append(_digest(ROOT / "results/full/h2_table2.json"))
    if shot.blender:
        sources.append(_digest(shot.blender / "meta.json"))
        sources.extend((inspect.getsource(compose.finish_tags),
                        inspect.getsource(compose.delivery_label),
                        _digest(VIDEO / "blender/labels.py")))
        raw = shot.blender / "raw"
        if (raw / "meta.json").is_file():
            sources.append(_digest(raw / "meta.json"))
            sources.append(_digest(shot.blender.parent / "data3d.npz"))
        for i in range(shot.timing.n_frames):
            for folder in ((shot.blender, raw) if raw.is_dir() else (shot.blender,)):
                stat = (folder / f"frame_{i:05d}.png").stat()
                sources.append((stat.st_size, stat.st_mtime_ns))
    # Hash the renderer separately from the mux/report code. A prose or audio
    # change in one chapter does not expire another chapter's pictures.
    sources.append(inspect.getsource(_render))
    sources.append(inspect.getsource(_frame))
    # Two WAVs can have the same duration and different sentence pauses.
    sources.append([(p.text, round(p.start - shot.timing.start, 6))
                    for c in shot.timing.captions for p in compose.caption_parts(c)])
    payload = [sources, shot.entry, shot.timing.key, shot.index, shot.total, shot.items,
               shot.fps, shot.count, data_hash, name in COLOURED,
               shot.meta if name in {"s1_hook", "s9_outlook"} else None]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _inputs():
    import numpy as np
    from video.scenes.observations import observations

    with np.load(DATA, allow_pickle=False) as archive:
        data = dict(archive)
    # Overlay-only observations must not cause an encoder refit or rewrite
    # the B24 display arrays shared with the Blender stage.
    data["arm_codes"] = arm_codes(data)
    data.update(observations(data["doses"], data["budgets"][0]))
    values = storyboard_values()
    n = int(values["cfg-splits-n_blocks"]) * int(values["cfg-seeds-n_seeds"])
    if len(data["fit_keys"]) != n:
        raise ValueError(f"Expected {n} registered GRAE fits per dose")
    return data, values


def _frame(shot: Shot, i: int, data: dict, values: dict):
    from PIL import Image
    from video.overlay import Frame

    scene = shot.timing
    background = None
    tags = []
    resized = []
    if shot.blender:
        import numpy as np
        from video.blender.labels import labels_for_frame

        index = min(scene.n_frames - 1, round(i * FPS / shot.fps))
        name = f"frame_{index:05d}.png"
        with Image.open(shot.blender / name) as source:
            background = source.convert("RGB")
        if "_stage_data" not in data:
            with np.load(shot.blender.parent / "data3d.npz", allow_pickle=False) as archive:
                data["_stage_data"] = dict(archive)
        original = labels_for_frame(scene, index, data["_stage_data"])
        if original:
            with Image.open(shot.blender / "raw" / name) as raw:
                background, tags = compose.finish_tags(background, raw.convert("RGB"), original)
            resized = [t.text for t, source in zip(tags, original, strict=True) if t is not source]
    frame = Frame(scene, i / shot.fps, data, shot.items, values, shot.meta,
                  shot.fps / FPS, background)
    frame.resized_tags = resized
    frame.stage_labels = len(tags)
    if tags:
        frame.min_ink = min(t.box[3] - t.box[1] for t in tags)
    importlib.import_module("video.scenes." + scene.id).draw(frame)
    wheel = (scene.id in COLOURED and not frame._end_card
             and (scene.id != "s8_decoy" or frame.at(2) <= frame.t < frame.at(3)))
    frame.chrome(shot.index, shot.total, wheel)
    return frame


def _render(shot: Shot, target: Path, key: str) -> dict:
    from imageio_ffmpeg import get_ffmpeg_exe
    from video.style import HEIGHT, WIDTH

    start = perf_counter()
    data, values = _inputs()
    seen = set()
    resized = set()
    max_labels, min_ink = 0, HEIGHT
    dims = f"{WIDTH * shot.fps // FPS}x{HEIGHT * shot.fps // FPS}"
    with TemporaryDirectory(dir=target.parent) as temp:
        movie = Path(temp) / target.name
        command = [get_ffmpeg_exe(), "-hide_banner", "-v", "error", "-nostdin",
                   "-f", "rawvideo", "-pix_fmt", "bgra", "-s", dims,
                   "-framerate", str(shot.fps), "-i", "pipe:0", "-an",
                   "-filter_threads", "1", "-c:v", "libx264", "-threads", "1",
                   "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", str(movie)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
            try:
                for i in range(shot.count):
                    frame = _frame(shot, i, data, values)
                    seen.update(frame.shown)
                    resized.update(frame.resized_tags)
                    max_labels = max(max_labels, frame.stage_labels)
                    min_ink = min(min_ink, frame.min_ink)
                    proc.stdin.write(frame.pixels)
            finally:
                proc.stdin.close()
            if proc.wait():
                raise RuntimeError(f"Encoding failed for {shot.timing.id}")
        missing = set(range(len(shot.items))) - seen
        if missing:
            raise ValueError(f"{shot.timing.id} did not show script items {sorted(missing)}")
        record = {"key": key, "sha256": _digest(movie), "seconds": perf_counter() - start,
                  "frames": shot.count, "items": len(seen), "max_labels": max_labels,
                  "min_ink": min_ink, "resized_tags": sorted(resized)}
        if shot.blender:
            # Retain the metadata of the actual frames under the overlay even
            # if another render starts while we are joining the chapters.
            meta = shot.blender / "meta.json"
            record["blender"] = json.loads(meta.read_text())
            if not accepts_footage(shot.timing, meta) or _key(shot, _digest(DATA)) != key:
                raise RuntimeError(f"{shot.timing.id} Blender footage changed during render")
        stamp = movie.with_suffix(".json")
        stamp.write_text(json.dumps(record, indent=2))
        movie.replace(target)
        stamp.replace(target.with_suffix(".json"))
    return record


def _cached(target, key):
    try:
        record = json.loads(target.with_suffix(".json").read_text())
        if record["key"] == key and record["sha256"] == _digest(target):
            return record
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def _render_all(shots):
    data_hash = _digest(DATA)
    shots[0].folder.mkdir(parents=True, exist_ok=True)
    movies, records, pending = [], {}, {}
    # Three rasterizers with one single-threaded encoder each. Blender can render
    # concurrently without the two pipelines oversubscribing the machine.
    with ProcessPoolExecutor(max_workers=3) as pool:
        for shot in shots:
            key = _key(shot, data_hash)
            movie = shot.movie
            movies.append(movie)
            record = _cached(movie, key)
            if record:
                print(f"{shot.timing.id}: cached", flush=True)
                records[shot.timing.id] = dict(record, cached=True)
            else:
                pending[pool.submit(_render, shot, movie, key)] = shot.timing.id
        for job in as_completed(pending):
            name = pending[job]
            records[name] = record = dict(job.result(), cached=False)
            print(f"{name}: {record['frames']} frames in {record['seconds']:.1f} s", flush=True)
    print(f"Rendered {len(pending)} of {len(shots)} scenes.", flush=True)
    return movies, records


def preview_checks() -> None:
    """Sample all fallback scenes at cue transitions, including their tails."""
    import numpy as np

    shots, _ = _plan(load_script(), [], False, True)
    data, values = _inputs()
    for shot in shots:
        scene = shot.timing
        times = [0, shot.count - 1]
        for i in range(len(scene.captions)):
            a, b = scene.local(i)
            times.extend(round(FPS * (a + t * (b - a))) for t in (.02, .5, .99))
        seen = set()
        for i in times:
            frame = _frame(shot, i, data, values)
            seen.update(frame.shown)
            if np.ptp(frame.pixels[130:930:8, ::8, 1]) < 40:
                raise ValueError(f"Empty stage in {scene.id} at frame {i}")
        if seen != set(range(len(shot.items))):
            raise ValueError(f"Missing text in {scene.id}. Saw indices {seen}")


def _findings() -> list[str]:
    """Record review scope and dispositions for the complete storyboard."""
    # Each row corresponds to one numbered finding in video-review1.md.
    rows = (
        "The even reference has no offset arcs or overprinted label.",
        "All panels and the displayed neighbours use one registered code.",
        "Tracked angle, firing and population state labels in the hook.",
        "Needle head colour and shorter neutral tail.",
        "Hue of inactive pillars.",
        "Panel labels start at 36 px. The key marks all four cardinal angles.",
        "The opening projection settles into the first card. Unlit cards stay dark.",
        "The folded figure-eight is labelled schematic.",
        "The neighbour dial has coloured ticks, a 0° mark and stronger votes.",
        "The ladder stays above three example intervals and the 5° line.",
        "White callouts appear at the AE and GRAE cue boundaries and persist.",
        "A larger four-mark key sits between the training panels.",
        "Solid 20 s guards appear on the training side of held-out blocks in scene 5.",
        "Highlights and axes have no decorative sliding markers.",
        "Four proportional sub-captions guide the ladder highlights at 42 px.",
        "Each readout label is centred on its source rung.",
        "The counter reads training step N / 650. The note identifies the single fit.",
        "The timeline uses a separate palette and an explicit fold-role legend.",
        "Recorded and simulated cell labels under the closing pair of rings.",
        "Beads, arc length, true ticks and rigid-error key inside the 3-D view.",
        "Each failed prediction and the pilot discrepancy has a numerical result.",
        "The gap names the supervised comparator. The Bayesian reference fades at ordering.",
        "The loop ratio names both lifetimes and uses a division sign and a labelled axis.",
        "The column spells out gap names and keeps the verdict with its estimate.",
        "The metric appears late in cue 3. Five fold dots and the range follow in cue 4.",
        "The simulated bar, interval and label enter together at the measured value.",
        "Three full-size animated cards compress into a strip above the failure rows.",
        "Each dose segment waits for its second observed endpoint.",
        "Two coloured leaders identify the torus circles and the schematic states the limit.",
        "Planned animal and sleep vignettes fade before the end card.",
        "The paired benefit interval visibly straddles the 5° margin.",
        "The axis reads decoy copies. Untuned cells have a separate control slot.",
        "The rigid readout and its explanation enter with the first caption.",
        "Outlook reference dial aligned with the common colour wheel.",
        "The paired code cards are 540 px wide each and accompany the fit scatter.",
        "Chart type is at least 30 px. REM sleep stays together and verdicts use colour.",
        "The code comparison has no advance dose curve or interpolated benefits.",
        "In-scene keys for the main ring, straightening and population comparison.",
        "The failed break-point row includes the fold range at 16 copies.",
        "Each of the four rows includes its numbers and appears separately.",
        "The control uses its actual interval without a falling intermediate estimate.",
        "The rigid item remains visible through the 12-label bracket and meeting marker.",
        "Both persistence comparisons explicitly identify the null maximum.",
        "The labelled dose chart replaces the two ambiguous benefit meters.",
        "The 24-copy point and its interval appear between the two named doses.",
        "The single paired display fit is distinguished from all 20 registered GRAE fits.",
        "The challenges fill the stage before the four rows take over.",
        "Closed, unresolved and open examples are labelled schematic under the ladder.",
        "Recorded and even-tuning labels in the closing comparison.",
        "White marks and text distinguish the fold from the open centre.",
        "The outlook ruler follows the same counter-clockwise angle convention.",
        "Labels and fade-out of the planned animal and REM vignettes.",
        "Each panel uses the same plain-language label clear of the reference dial.",
        "Named gaps, separate Bayesian reference and staged 12 → 48 → 720 comparison.",
    )
    blender = {3, 4, 5, 19, 20, 30, 34, 38, 49, 51, 52}
    first = [
        "", "## Review round 1", "",
        "The table covers the full storyboard. B28 owns the elements inside the Blender "
        "frames. The scene table above identifies the footage in this export.", "",
        "Finding | Status | Change or B28 scope", "---|---|---",
        *(f"F{i} | {'B28' if i in blender else 'fixed'} | {detail}"
          for i, detail in enumerate(rows, 1)),
    ]
    # Keep the complete review ledger in selected and fallback builds too.
    # The scene table, not the scope assignment, identifies the actual footage.
    second = (
        "The PCA hand-off matches the final 74 px scale and vertical offset.",
        "Three dark panels fade in as the projected cloud settles.",
        "Pillar height uses the square root of the spike count.",
        "All three questions use 44 px bold type.",
        "The reference dial names the even 30° steps.",
        "Keep the unit count synchronized with the firing display.",
        "Training reaches steps 60, 150 and 650 at the three caption ends.",
        "Retain the panel scaling disclosure in this report.",
        "The interval axis names the gap in error in degrees.",
        "Keep the cut between the network and the readout ladder.",
        "The script places training in Approach.",
        "Only the AE crossing has a leader. The open centre has a circle.",
        "Retain the original schematic size and secondary labels.",
        "Four short reveals leave the rows stationary between clauses.",
        "Roundness appears on the sentence about the nearly circular ring.",
        "The null bars finish in the first fifth of the persistence caption.",
        "The fold range uses 36 px Helvetica Neue at y = 650. The glyphs span 29 px.",
        "Only the recorded ring has an arc callout.",
        "The recorded label follows the bead label.",
        "An amber ≠ distinguishes the pilot discrepancy from three failed predictions.",
        "Wake-time ticks display whole seconds.",
        "The 24-copy estimate waits until after seven degrees is spoken.",
        "The opening outlook labels identify the ring and ruler.",
        "The curves reach 720 labels halfway through the last caption.",
        "A larger control square and one expanding ring precede the longer pause.",
        "Three script items distinguish the one fit and its two colourings.",
        "The closing title fits on one line beside the ring.",
        "The scatter zooms only during holds at 24 and 31 copies.",
        "The labelled persistence comparison holds at full size for about three seconds.",
        "The dose meter rests at each measured dose between movements.",
        "The final two estimates and segments start at 66% and 74% of the cue.",
        "Both completed curves remain visible for about 2.6 seconds.",
        "The two-line paired C4 estimate and interval use the report macros.",
        "The recorded ring identifies its one fit until the population swap.",
        "Keep the schematic and its narration-linked highlights.",
        "The scatter limits stay fixed during each transfer between doses.",
        "The earlier Q note retains the Poisson and post hoc qualifications.",
        "The outlook labels clear the stage for the planned tests.",
        "Only the fold range changes size and position in the gap column.",
        "The shorter metric question fits the same width and size as its peers.",
        "Both colour keys appear without positional prefixes.",
        "The shaded band names the 5° agreement from 48 labels onward.",
        "The bracket matches the scrambled control and its contrast label.",
        "The example intervals start at 8%, 24% and 42% of the last caption.",
    )
    statuses = {i: "B30" for i in (3, 18, 19, 23, 38)}
    statuses.update({i: "not in this round" for i in (6, 8, 10, 13, 35)})
    return first + [
        "", "## Review round 2", "",
        "B30 covers labels within the Blender frames. G44 covers the decision "
        "intervals only. The three unnumbered suggestions were dropped in review.", "",
        "Finding | Status | Change or scope", "---|---|---",
        *(f"G{i} | {statuses.get(i, 'fixed')} | {detail}"
          for i, detail in enumerate(second, 1)),
    ]


def _report(out, shots, cut, records, checks, seconds):
    fps = shots[0].fps
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    meta = shots[0].meta
    voice = (f"Kokoro, `{meta['kokoro_voice']}` at {meta['kokoro_speed']}×"
             if meta.get("engine") == "kokoro" else f"macOS say, {meta['rate_wpm']} wpm")
    lines = ["# Course video · version 3", "",
             f"Built {timestamp} in {seconds:.1f} s. "
             f"Timeline {cut[-1].end:.3f} s. Encoded duration {checks['duration_s']:.3f} s "
             f"at {fps} fps. Script limit {meta['max_total_s']} s.", "",
             f"Speech settings in the script are {voice}. "
             f"The assembled picture contains {sum(shot.count for shot in shots):,} frames.", "",
             "## Scenes", "",
             "Scene | Start (s) | Duration (s) | Frames | Source | Peak labels | "
             "Min ink (px) | Render (s) | Cache",
             "---|---:|---:|---:|---|---:|---:|---:|---"]
    for shot, scene in zip(shots, cut, strict=True):
        r = records[scene.id]
        source = "2-D"
        if shot.blender:
            source = "Blender (labelled)" if r["blender"].get("labels") else "Blender"
        lines.append(f"{scene.id} | {scene.start:.3f} | {scene.duration:.3f} | {shot.count} | "
                     f"{source} | {r['max_labels']} | {r['min_ink']} | {r['seconds']:.2f} | "
                     f"{'hit' if r['cached'] else 'rendered'}")
    resized = sorted({tag for r in records.values() for tag in r["resized_tags"]})
    lines += ["", "Ink heights use the 1080p design scale. Render times on cache hits "
              "refer to the original scene render.", "",
              "## Checks", "",
              "Both files contain identical H.264 yuv420p pictures. The silent copy has "
              "no audio. The narrated copy has one 48 kHz stereo AAC stream at "
              f"{checks['audio_kbps']} kb/s. The maximum absolute lag across "
              f"{checks['captions']} original audio cues against timing.csv was "
              f"{1000 * checks['max_lag_s']:.3f} ms. "
              f"The burned-in captions and SRT use {checks['display_cues']} display cues. "
              f"The build sampled {checks['review_frames']} review frames at 2 s intervals.",
              "", f"The renderer verified all {sum(r['items'] for r in records.values())} "
              "storyboard items. It checks each frame for text collisions, stage bounds and "
              "at least 34 px of ink. The eight-label limit includes in-scene tags and "
              "excludes numeric ticks and the angle key's 0° mark. Stage labels have at most "
              "four words and 30 characters, with a separate allowance for credits. "
              "Headings fade from 3.0 to 3.4 s. Captions use 42 px type.",
              "", "The four-second hold check samples the decoded stage at 3 Hz. "
              "It excludes the heading, captions, progress line and closing card.",
              "", f"Blender tag check at export resolution recorded `resized_tags = {resized}`.",
              "", "## Storyboard and data", ""]
    for shot in shots:
        if shot.timing.id in HERO and not shot.blender:
            lines.append(f"- {shot.timing.id} uses the 2-D version. Matching Blender footage "
                         "was unavailable or disabled.")
        if shot.blender:
            info = records[shot.timing.id]["blender"]
            lines.append(f"- {shot.timing.id} uses Blender key "
                         f"`{info.get('render_key', 'unspecified')[:12]}` "
                         f"with frame stride {info.get('rendered_every', 1)}.")
            tags = records[shot.timing.id]["resized_tags"]
            if tags:
                lines.append(f"- The compositor enlarged {', '.join(f'‘{s}’' for s in tags)} "
                             "around the tracked centres, after checking clearance on the "
                             "unlabelled images. The cached frames remain unchanged.")
    ids = {shot.timing.id for shot in shots}
    manifest = json.loads(DATA.with_suffix(".json").read_text())
    if "s1_hook" in ids:
        lines.append("- The key follows the tracked angle on the Blender clip clock. "
                     "The strip contains 25 consecutive count windows, one column per "
                     "200 ms, with 31 units ordered by preferred direction.")
    if "s3_approach" in ids:
        schematic_s = next(s.duration for s in cut if s.id == "s3_approach")
        lines.append(f"- The animated model schematic stays visible for all {schematic_s:.3f} s. "
                     "The input bars use recorded counts. The four held-out codes come from "
                     "h2_predictions.npz. The outlined decoder bars echo the input as an "
                     "illustrative reconstruction. The PHATE symbol is a plain ring because "
                     "the archive has no PHATE coordinates. The three decision intervals "
                     "illustrate the 5° rule.")
    if "s4_codes" in ids:
        lines.append(f"- Training is shown every {manifest['snapshot_stride']} steps with "
                     f"interpolation between saved codes. The display seed is {manifest['seed']}. "
                     "Each panel scales both coordinates equally to fit its own extent.")
    if "s5_challenges" in ids:
        lines.append("- The session timeline uses the actual five split boundaries and "
                     "20 s training-side guards. The 20 s resampling animation is illustrative. "
                     "The pilot comparison uses the explicitly marked pilot value from "
                     "feasibility_probe/probe_results.json and the full-run report macro.")
    if "s6_main" in ids:
        lines.append(f"- Ring illustrations use figure fold {manifest['figure_fold']}. "
                     "The two bars compare the GRAE and supervised kNN errors under natural "
                     "coverage. The supervised value comes from h2_table2.json "
                     f"(`{_digest(ROOT / 'results/full/h2_table2.json')}`). "
                     "The Bayes mark is a separate reference. "
                     "Five dots show the GRAE metric gaps by fold from h2_gaps.json. "
                     "The whiskers show pooled intervals.")
    if "s7_labels" in ids:
        lines.append("- The bracket and inset use the paired C3 contrast in h3_budget.json. "
                     "The three coloured bands show individual model intervals. The small "
                     "ring counts labelled windows, with illustrative angular positions.")
    if "s8_decoy" in ids:
        data, values = _inputs()
        counts = data["following"].sum(axis=1)
        lines.append("- The scatter matches GRAE fits by fold and seed in h4_titration.json. "
                     "Counts below the diagonal by dose are "
                     + ", ".join(f"{int(k)} copies → {int(n)}/{len(data['fit_keys'])}"
                                 for k, n in zip(data["doses"], counts, strict=True))
                     + ". Motion between measurements is illustrative. The chart uses "
                     "observed benefits and their intervals. The untuned control has a "
                     "separate slot on the same vertical scale. The unlabelled bracket "
                     "connects the 31-copy point to its scrambled control. The corresponding "
                     f"paired C4 contrast from numbers.tex is {values['Cfour']}° "
                     f"[{values['CfourLo']}, {values['CfourHi']}].")
        lines.append(f"- The two colourings share {manifest['paired_decoy_windows']:,} of "
                     f"{manifest['decoy_test_windows']:,} held-out windows with both angles "
                     "observed. Missing shifted angles affect only this display.")
    lines += ["", "This build reads existing results and display arrays. It fits no models. "
              "Archive input hashes are in `video/cache/data.json`.", "",
              "<details><summary>Review history for earlier cuts</summary>", "",
              "These entries document previous edits. The version 3 storyboard and "
              "measurements above describe the current export.", ""]
    lines += _findings()
    lines += ["", "</details>"]
    (out / "BUILD_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Build all scenes or a chapter selection without replacing a full export."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", action="store_true")
    parser.add_argument("--scenes", help="Comma-separated scene IDs in storyboard order")
    parser.add_argument("--no-blender", action="store_true")
    args = parser.parse_args()
    start = perf_counter()
    script = load_script()
    selected = args.scenes.split(",") if args.scenes is not None else []
    shots, cut = _plan(script, selected, args.draft, args.no_blender)
    out = VIDEO / "out"
    if args.draft:
        out /= "draft"
    if selected:
        out /= "selection"
    movies, records = _render_all(shots)
    checks = compose.compose(cut, movies, out, shots[0].fps, script["meta"]["max_total_s"])
    _report(out, shots, cut, records, checks, perf_counter() - start)
    print(f"Verified {out.relative_to(ROOT)} {checks}", flush=True)


if __name__ == "__main__":
    main()
