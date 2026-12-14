"""Synthesize the narration of video/script.yaml.

Two engines, chosen by ``meta.engine`` in the script:

* ``kokoro`` (default for the third version): the local neural voice
  Kokoro-82M through ``kokoro-onnx``. Nothing leaves the machine. It needs the
  video runtime and the two model files in ``video/cache/kokoro/`` (see
  video/README.md)::

      .venv-video/bin/python video/tts.py

* ``say``: the macOS voice. Run it outside any sandbox (`say` writes empty
  files when sandboxed)::

      .venv/bin/python video/tts.py

Writes one WAV per caption to ``video/cache/audio/<scene>_<index>.wav``
(22.05 kHz, 16-bit mono) and ``video/cache/audio/durations.json`` mapping each
scene id to a list of ``{"index", "text", "file", "seconds", "key"}`` records.
A caption whose text and voice settings are unchanged is not synthesized again.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import wave
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _voices() -> set[str]:
    out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, check=True).stdout
    # Voice names may contain spaces; the locale column starts at the first xx_XX token.
    names = set()
    for line in out.splitlines():
        parts = line.split()
        for i, tok in enumerate(parts):
            if len(tok) == 5 and tok[2] == "_":
                # "Daniel (English (UK))" is addressed as "Daniel".
                names.add(" ".join(parts[:i]).split(" (")[0])
                break
    return names


KOKORO_DIR = ROOT / "video" / "cache" / "kokoro"
OUT_HZ = 22050          # video/compose.py expects 22.05 kHz 16-bit mono
TARGET_RMS = 0.085      # same loudness for every caption
PEAK = 0.94


@lru_cache(maxsize=1)
def _kokoro():
    from kokoro_onnx import Kokoro

    model, voices = KOKORO_DIR / "kokoro-v1.0.onnx", KOKORO_DIR / "voices-v1.0.bin"
    if not (model.is_file() and voices.is_file()):
        raise SystemExit(f"Kokoro model files are missing in {KOKORO_DIR}: see video/README.md")
    return Kokoro(str(model), str(voices))


def _kokoro_wav(spoken: str, voice: str, speed: float, path: Path) -> None:
    """Synthesize one caption, trim its silence, level it and write 22.05 kHz PCM."""
    import numpy as np
    from scipy.signal import resample_poly

    lang = "en-gb" if voice.startswith("b") else "en-us"
    samples, hz = _kokoro().create(spoken, voice=voice, speed=speed, lang=lang)
    x = np.asarray(samples, dtype=np.float64)
    loud = np.flatnonzero(np.abs(x) > 0.01 * np.abs(x).max())
    pad = int(0.04 * hz)   # keep 40 ms so onsets and releases are not clipped
    x = x[max(0, loud[0] - pad): loud[-1] + pad]
    if hz != 24000:
        raise SystemExit(f"unexpected Kokoro sample rate {hz}")
    x = resample_poly(x, 147, 160)   # 24 kHz -> 22.05 kHz
    x *= TARGET_RMS / np.sqrt(np.mean(x * x))
    x *= min(1.0, PEAK / np.abs(x).max())
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(OUT_HZ)
        w.writeframes(np.rint(32767 * x).astype("<i2").tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--script", type=Path, default=ROOT / "video" / "script.yaml")
    parser.add_argument("--out", type=Path, default=ROOT / "video" / "cache" / "audio")
    args = parser.parse_args()
    script = yaml.safe_load(args.script.read_text())
    meta = script["meta"]
    engine = meta.get("engine", "say")
    if engine == "kokoro":
        voice = meta["kokoro_voice"]
    else:
        have = _voices()
        voice = next((v for v in [meta["voice"], *meta["voice_fallbacks"]] if v in have), None)
        if voice is None:
            raise SystemExit("none of the voices in script.yaml is installed")
    rate = int(meta["rate_wpm"])
    pronounce = meta.get("pronounce") or {}
    args.out.mkdir(parents=True, exist_ok=True)
    result: dict[str, list[dict]] = {}
    total = 0.0
    for scene in script["scenes"]:
        rows = []
        rate = int(scene.get("rate_wpm", meta["rate_wpm"]))   # optional per-scene rate
        for i, text in enumerate(scene["narration"]):
            spoken = text
            for written, said in sorted(pronounce.items(), key=lambda kv: -len(kv[0])):
                spoken = re.sub(rf"(?<![A-Za-z]){re.escape(written)}(?![A-Za-z'])", said, spoken)
            speed = float(scene.get("kokoro_speed", meta.get("kokoro_speed", 1.0)))
            setting = f"kokoro|{speed}" if engine == "kokoro" else str(rate)
            key = hashlib.sha256(f"{voice}|{setting}|{spoken}".encode()).hexdigest()[:16]
            path = args.out / f"{scene['id']}_{i:02d}.wav"
            stamp = path.with_suffix(".key")
            if not (path.exists() and stamp.exists() and stamp.read_text() == key):
                if engine == "kokoro":
                    _kokoro_wav(spoken, voice, speed, path)
                else:
                    subprocess.run(["say", "-v", voice, "-r", str(rate), "-o", str(path),
                                    "--file-format=WAVE", "--data-format=LEI16@22050", spoken],
                                   check=True)
                stamp.write_text(key)
            with wave.open(str(path)) as w:
                seconds = w.getnframes() / w.getframerate()
            if seconds < 0.3:
                raise SystemExit(f"{path} is empty: run outside the sandbox")
            rows.append({"index": i, "text": text, "file": str(path.relative_to(ROOT)),
                         "seconds": round(seconds, 3), "key": key})
            total += seconds
        result[scene["id"]] = rows
    (args.out / "durations.json").write_text(json.dumps(
        {"engine": engine, "voice": voice, "rate_wpm": int(meta["rate_wpm"]),
         "speech_seconds": round(total, 2), "scenes": result},
        indent=1))
    print(f"engine {engine}, voice {voice}, speech {total:.1f} s")
    for sid, rows in result.items():
        print(f"  {sid}: {sum(r['seconds'] for r in rows):.1f} s in {len(rows)} captions")


if __name__ == "__main__":
    main()
