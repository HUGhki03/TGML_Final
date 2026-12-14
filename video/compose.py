"""Assemble cached pictures and narration, then verify the exported movies."""

from __future__ import annotations

import csv
from dataclasses import replace
import filecmp
from functools import lru_cache
from math import ceil
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
import wave

from video.timing import Caption, FPS, ROOT, SceneTiming

if TYPE_CHECKING:
    import numpy as np
    from PIL import Image
    from video.blender.labels import Label

SOURCE_HZ = 22_050
SILENT = "tgml_final_silent_captioned.mp4"
NARRATED = "tgml_final_narrated.mp4"


def delivery_label(tag: Label) -> Label:
    """Keep the tracked centre and enforce 34 px of ink at the export size.

    Three shortened tags have lost their descenders. Reuse the source font
    and mask renderer. Leave labels that already meet the floor unchanged.
    """
    from video.blender.labels import _mask

    x, y, right, bottom = tag.box
    if bottom - y >= 34:
        return tag
    if tag.text not in {"31 neurons", "ruler", "second animal"}:
        raise ValueError(f"Unexpected small Blender label {tag.text!r}")
    size = tag.size
    while _mask(tag.text, size).height < 34:
        size += 1
    w, h = _mask(tag.text, size).size
    left = round((x + right - w) / 2)
    top = round((y + bottom - h) / 2)
    return replace(tag, size=size, box=(left, top, left + w, top + h))


def finish_tags(image: Image.Image, raw: Image.Image,
                tags: list[Label]) -> tuple[Image.Image, list[Label]]:
    """Check in-scene type and enlarge short masks in memory on the final cut."""
    from video.blender.labels import draw_labels
    from video.style import HEIGHT, STAGE_3D, WIDTH

    if image.size != raw.size:
        raise ValueError("Mismatched source frames for Blender tags")
    out = image
    scale = raw.width / WIDTH
    if raw.height != round(scale * HEIGHT):
        raise ValueError("Unexpected Blender frame dimensions")
    final = []
    left, top, right, bottom = STAGE_3D
    for original in tags:
        tag = delivery_label(original)
        x, y, r, b = tag.box
        if (len(tag.text) > 30 or len(tag.text.split()) > 4 or b - y < 34
                or not (left <= x < r <= right and top <= y < b <= bottom)):
            raise ValueError(f"Invalid Blender tag {tag.text!r} at {tag.box}")
        for other in final:
            x0, y0, x1, y1 = other.box
            if x < x1 and r > x0 and y < y1 and b > y0:
                raise ValueError(f"Overlapping Blender tags {tag.text!r}, {other.text!r}")
        box = tuple(round(k * scale) for k in tag.box)
        under = raw.crop(box)
        if max(hi for _, hi in under.getextrema()) > 100:
            raise ValueError(f"Blender tag {tag.text!r} covers geometry")
        if tag is not original:
            # The expanded mask contains the entire old label. Restore the
            # unlabelled pixels first, so there are no double-stroked edges.
            if out is image:
                out = image.copy()
            out.paste(under, box)
            draw_labels(out, [tag])
        final.append(tag)
    return out, final


def _stamp(seconds: float) -> str:
    # Round *before* splitting into fields, including the carry at 59.9995 s.
    minutes, millis = divmod(round(seconds * 1000), 60_000)
    hour, minute = divmod(minutes, 60)
    sec, ms = divmod(millis, 1000)
    return f"{hour:02d}:{minute:02d}:{sec:02d},{ms:03d}"


def _sentence_breaks(cap: Caption, estimates: list[float]) -> list[float]:
    """Snap display-only cuts to nearby pauses in the existing recording."""
    if not (ROOT / cap.file).is_file():
        return estimates
    import numpy as np

    # A fricative or a gap between words can be quiet for a few frames.
    # Look for sustained pauses, near the expected sentence boundaries.
    signal = np.frombuffer(_samples(cap), "<i2").astype(float)
    hop = round(.010 * SOURCE_HZ)
    frames = signal[:len(signal) // hop * hop].reshape(-1, hop)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    quiet = rms < .05 * np.sqrt(np.mean(signal**2))
    edges = np.flatnonzero(np.diff(np.r_[0, quiet, 0])).reshape(-1, 2)
    spans = edges * hop / SOURCE_HZ
    midpoints = [cap.start + .5 * (a + b) for a, b in spans if b - a >= .30]
    cuts = []
    for t in estimates:
        near = [mid for mid in midpoints if abs(mid - t) <= .50]
        cuts.append(min(near, key=lambda mid: abs(mid - t)) if near else t)
    boundaries = [cap.start, *cuts, cap.end]
    return cuts if all(a < b for a, b in zip(boundaries, boundaries[1:])) else estimates


@lru_cache(maxsize=256)
def caption_parts(cap: Caption) -> tuple[Caption, ...]:
    """Partition long WAV cues into contiguous, pause-aligned display times.

    All times are absolute seconds. Preserve the WAV index and path so a
    display cue cannot be mistaken for a second recording.
    """
    sentences = re.split(r"(?<=[.!?])\s+", cap.text)
    if len(sentences) <= 2:
        return (cap,)
    # Keep the short introductory question with its answer. At this rate,
    # "Why?" alone would flash by in about a quarter of a second.
    if len(sentences[0].split()) == 1:
        sentences[:2] = [" ".join(sentences[:2])]
    total = sum(map(len, sentences))
    estimates, chars = [], 0
    for text in sentences[:-1]:
        chars += len(text)
        estimates.append(cap.start + (cap.end - cap.start) * chars / total)
    times = [cap.start, *_sentence_breaks(cap, estimates), cap.end]
    return tuple(replace(cap, text=text, start=start, end=end)
                 for text, start, end in zip(sentences, times[:-1], times[1:], strict=True))


def write_timing(scenes: list[SceneTiming], out: Path) -> None:
    """Export SRT display cues and CSV recording rows plus any display splits."""
    out.mkdir(parents=True, exist_ok=True)
    with (out / "timing.csv").open("w", newline="", encoding="utf-8") as table, \
            (out / "captions.srt").open("w", encoding="utf-8") as srt:
        writer = csv.writer(table)
        writer.writerow(("scene", "caption", "start_s", "end_s", "text", "part"))
        cue = 0
        for scene in scenes:
            writer.writerow((scene.id, "", f"{scene.start:.3f}", f"{scene.end:.3f}",
                             scene.heading, ""))
            for cap in scene.captions:
                writer.writerow((scene.id, cap.index, f"{cap.start:.3f}", f"{cap.end:.3f}",
                                 cap.text, ""))
                parts = caption_parts(cap)
                for i, part in enumerate(parts, 1):
                    if len(parts) > 1:
                        writer.writerow((scene.id, cap.index, f"{part.start:.3f}",
                                         f"{part.end:.3f}", part.text, i))
                    cue += 1
                    srt.write(f"{cue}\n{_stamp(part.start)} --> {_stamp(part.end)}\n"
                              f"{part.text}\n\n")


def _ffmpeg(*args: str | Path, pcm: bytes | None = None) -> subprocess.CompletedProcess[bytes]:
    # The timing exporters also run in the analysis environment without a codec.
    from imageio_ffmpeg import get_ffmpeg_exe

    cmd = [get_ffmpeg_exe(), "-nostdin", "-hide_banner", "-nostats", "-xerror",
           "-filter_threads", "2", *args]
    result = subprocess.run(cmd, input=pcm, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-4000:])
    return result


def _samples(cap: Caption) -> bytes:
    with wave.open(str(ROOT / cap.file), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (SOURCE_HZ, 1, 2):
            raise ValueError(f"{cap.file} must be {SOURCE_HZ} Hz 16-bit mono PCM")
        data = wav.readframes(wav.getnframes())
    if not data or abs(len(data) / (2 * SOURCE_HZ) - (cap.end - cap.start)) > .001:
        raise ValueError(f"Stale or incomplete audio for {cap.file}")
    return data


def _narration(scenes: list[SceneTiming]) -> bytes:
    # Absolute offsets prevent rounding drift when a long series of clips
    # has durations rounded to milliseconds in durations.json.
    pcm = bytearray(2 * round(scenes[-1].end * SOURCE_HZ))
    previous = 0
    for scene in scenes:
        for cap in scene.captions:
            data = _samples(cap)
            start = 2 * round(cap.start * SOURCE_HZ)
            end = start + len(data)
            if start < previous or end > len(pcm):
                raise ValueError(f"Overlapping or out-of-bounds audio for {cap.file}")
            pcm[start:end] = data
            previous = end
    return bytes(pcm)


def _mux(scenes: list[SceneTiming], movies: list[Path], work: Path, fps: int) -> None:
    manifest = work / "scenes.ffconcat"
    with manifest.open("w", encoding="utf-8") as stream:
        for scene, movie in zip(scenes, movies, strict=True):
            name = str(movie.resolve()).replace("'", r"'\''")
            frames = round(scene.end * fps) - round(scene.start * fps)
            stream.write(f"file '{name}'\nduration {frames / fps:.9f}\n")

    # Keep the compressed H.264 pictures unchanged in both files. A track tick
    # per frame also removes sub-frame rounding at the concat boundaries.
    _ffmpeg("-f", "concat", "-safe", "0", "-i", manifest, "-map", "0:v:0", "-c:v", "copy",
            "-video_track_timescale", str(fps), "-movflags", "+faststart", work / SILENT)
    _ffmpeg("-i", work / SILENT, "-f", "s16le", "-ar", str(SOURCE_HZ), "-ac", "1",
            "-i", "pipe:0", "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
            "-af", "pan=stereo|c0=c0|c1=c0", "-ar", "48000", "-ac", "2",
            "-c:a", "aac", "-b:a", "256k", "-threads", "1", "-movflags", "+faststart",
            work / NARRATED, pcm=_narration(scenes))


def _inspect(path: Path, fps: int, end: float, limit: float,
             narrated: bool) -> tuple[float, str, int]:
    """Probe the actual MP4 input streams and hash every compressed video packet."""
    result = _ffmpeg("-i", path, "-progress", "pipe:1", "-map", "0:v:0", "-c:v", "copy",
                     "-f", "hash", "-hash", "sha256", "pipe:1")
    info = result.stderr.decode(errors="replace").split("Stream mapping:")[0]
    report = result.stdout.decode()
    duration = re.search(r"Duration: (\d+):(\d+):([\d.]+)", info)
    if not duration:
        raise ValueError(f"Cannot read {path.name} duration\n{info}")
    h, m, s = map(float, duration.groups())
    seconds = h * 3600 + m * 60 + s
    if abs(seconds - end) > .1 or seconds > limit:
        raise ValueError(f"{path.name} duration {seconds} s, expected {end:.3f} s, max {limit} s")

    video = [line for line in info.splitlines() if "Stream #" in line and "Video:" in line]
    audio = [line for line in info.splitlines() if "Stream #" in line and "Audio:" in line]
    size = "1920x1080" if fps == FPS else "960x540"
    if (len(video) != 1 or not re.search(r"Video: h264\b.*\byuv420p\b", video[0])
            or not re.search(rf"\b{size}\b.*, {fps}(?:\.0+)? fps\b", video[0])):
        raise ValueError(f"{path.name} needs one {size} H.264 yuv420p {fps} fps stream: {video}")
    if len(audio) != int(narrated):
        raise ValueError(f"Unexpected audio streams in {path.name}: {audio}")
    kbps = 0
    if narrated:
        track = re.search(r"Audio: aac\b.*48000 Hz, stereo,.*?([0-9]+) kb/s", audio[0])
        if not track or (kbps := int(track[1])) < 160:
            raise ValueError(f"Expected stereo AAC 48 kHz, at least 160 kb/s: {audio[0]}")
    frames = re.findall(r"^frame=(\d+)", report, re.M)
    digest = re.search(r"^SHA256=([\da-f]{64})", report, re.M)
    if not digest or not frames or int(frames[-1]) != round(end * fps):
        raise ValueError(f"Missing or extra frames in {path.name}\n{report[-500:]}")
    return seconds, digest[1], kbps


def _check_sync(scenes: list[SceneTiming], work: Path) -> float:
    """Measure each decoded clip's lag against its CSV cue in seconds."""
    import numpy as np
    from scipy.signal import correlate

    # Include the track's presentation offset, including any AAC encoder delay.
    result = _ffmpeg("-copyts", "-i", work / NARRATED, "-map", "0:a:0", "-ac", "1",
                     "-af", f"aresample={SOURCE_HZ}:async=1:first_pts=0",
                     "-f", "f32le", "pipe:1")
    samples = np.frombuffer(result.stdout, "<f4")
    with (work / "timing.csv").open(newline="", encoding="utf-8") as table:
        starts = {(r["scene"], int(r["caption"])): float(r["start_s"])
                  for r in csv.DictReader(table) if r["caption"] and not r["part"]}
    margin = round(.2 * SOURCE_HZ)
    worst = 0.0
    for scene in scenes:
        for cap in scene.captions:
            cue = starts[scene.id, cap.index]
            target = round(cue * SOURCE_HZ)
            reference = np.frombuffer(_samples(cap), "<i2").astype(np.float32)
            begin = max(0, target - margin)
            area = samples[begin:target + len(reference) + margin]
            if len(area) < len(reference):
                raise ValueError(f"Truncated audio at {cap.file}")
            scores = correlate(area, reference, mode="valid", method="fft")
            offset = int(scores.argmax())
            match = area[offset:offset + len(reference)]
            denom = np.linalg.norm(match) * np.linalg.norm(reference)
            similarity = float(scores[offset] / denom) if denom else 0.
            lag = (begin + offset) / SOURCE_HZ - cue
            if not np.isfinite(similarity) or similarity < .9 or abs(lag) > .05:
                raise ValueError(f"{cap.file} at {cue:.3f} s: lag {lag:.5f} s, "
                                 f"waveform correlation {similarity:.3f}")
            worst = max(worst, abs(lag))
    return worst


def _check_motion(scenes: list[SceneTiming], frames: np.ndarray, hz: int) -> None:
    """Catch four-second holds in the decoded stage, excluding the end card."""
    import numpy as np

    length = 4 * hz
    if len(frames) < int(scenes[-1].end * hz):
        raise ValueError("Missing decoded stage samples")
    for scene in scenes:
        end = scene.captions[-1].start if scene.id == "s9_outlook" else scene.end
        # Test the whole range of motion, including loops that return to
        # their starting point. Ignore small codec fluctuations in dark areas.
        for i in range(ceil(scene.start * hz), ceil(end * hz) - length + 1):
            span = np.ptp(frames[i:i + length], axis=0)
            if np.count_nonzero(span > 20) < 16:
                raise ValueError(f"{scene.id} stage appears static from {i / hz:.2f} s")


def _review(scenes: list[SceneTiming], work: Path, fps: int) -> list[Path]:
    """Decode once for both the review stills and the stage-only motion test."""
    import numpy as np
    from video.style import STAGE

    step = 2 * fps
    hz = 3  # Exact frame indices at both 15 and 30 fps.
    x, y, right, bottom = (v * fps // FPS for v in STAGE)
    crop = f"crop={right - x}:{bottom - y}:{x}:{y}"
    check = _ffmpeg(
        "-threads", "3", "-i", work / NARRATED, "-map", "0:v:0", "-vf",
        rf"select=not(mod(n\,{step})),scale=960:540:flags=lanczos",
        "-fps_mode", "passthrough", "-q:v", "2", "-threads", "2",
        "-start_number", "0", work / "%05d.jpg",
        "-map", "0:v:0", "-vf",
        rf"select=not(mod(n\,{fps // hz})),{crop},scale=440:200,format=gray",
        "-fps_mode", "passthrough", "-threads", "1", "-f", "rawvideo", "pipe:1")
    _check_motion(scenes, np.frombuffer(check.stdout, np.uint8).reshape(-1, 200, 440), hz)
    paths = []
    for i, frame in enumerate(range(0, round(scenes[-1].end * fps), step)):
        scene = next(s for s in scenes if frame < round(s.end * fps))
        mm, ss = divmod(frame // fps, 60)
        path = work / f"{scene.id}_{mm:02d}{ss:02d}.jpg"
        (work / f"{i:05d}.jpg").replace(path)
        paths.append(path)
    return paths


def _publish(verified: Path, target: Path) -> None:
    """Avoid replacing identical files on repeat builds in a synced folder."""
    if target.is_file() and filecmp.cmp(verified, target, shallow=False):
        return
    verified.replace(target)


def compose(scenes: list[SceneTiming], movies: list[Path], out: Path,
            fps: int, max_total_s: float) -> dict:
    """Build both MP4s, timestamps and review frames from ordered scene movies.

    Parameters
    ----------
    scenes : list of SceneTiming
        Contiguous timeline from zero, with absolute cue times in seconds.
    movies : list of Path
        Silent H.264 scene files in the same order as the timeline.
    out : Path
        Publication directory. Existing deliverables survive a failed check.
    fps : int
        Frame rate in Hz, either the full rate or half for drafts.
    max_total_s : float
        Duration limit from the script, in seconds.
    """
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out, prefix=".compose-") as folder:
        work = Path(folder)
        write_timing(scenes, work)
        _mux(scenes, movies, work, fps)
        end = scenes[-1].end
        _, silent_hash, _ = _inspect(work / SILENT, fps, end, max_total_s, False)
        duration, digest, kbps = _inspect(work / NARRATED, fps, end, max_total_s, True)
        if digest != silent_hash:
            raise ValueError("The narrated and silent video streams differ")
        lag = _check_sync(scenes, work)
        images = _review(scenes, work, fps)
        review = out / "review"
        review.mkdir(exist_ok=True)
        stale = set(review.glob("s[0-9]*_*_[0-9][0-9][0-9][0-9].jpg"))
        for image in images:
            target = review / image.name
            _publish(image, target)
            stale.discard(target)
        for old in stale:
            old.unlink()
        for name in (SILENT, NARRATED, "captions.srt", "timing.csv"):
            _publish(work / name, out / name)
        return {"duration_s": round(duration, 3), "audio_kbps": kbps,
                "captions": sum(len(s.captions) for s in scenes),
                "display_cues": sum(len(caption_parts(c)) for s in scenes for c in s.captions),
                "max_lag_s": round(lag, 6), "review_frames": len(images)}
