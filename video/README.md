# Course video · version 3

Run from the repository root on macOS. With the archived inputs in place, the complete build is one command.

```sh
./video/make_video.sh
```

The build uses the project's Python 3.12 `.venv` to check the timeline and source hashes. Rendering uses a separate Python 3.13.9 `.venv-video`, Helvetica Neue and Arial Unicode MS. Install the video runtime from the lock file.

```sh
python3.13 -m venv .venv-video
.venv-video/bin/python -m pip install -r video/requirements-video.txt
```

## Inputs

- Restore the original display archive `video/cache/data.npz` and `video/cache/data.json`. These hold the dense training snapshots, paired decoy windows, recorded counts and source hashes. They are required even for previews. The build stops if the archive is missing or fails verification.
- Keep the matching `configs/frozen.yaml`, `feasibility_probe/probe_results.json` and files under `results/full/` available. The build reads `numbers.tex`, `h2_predictions.npz`, `h2_table2.json`, `h2_gaps.json`, `h3_budget.json`, `h4_titration.json` and `h5_symmetry.json`. It trains no models.
- The speech input consists of 44 existing WAVs and `durations.json` in `video/cache/audio/`. The build never calls the speech engine.
- Scenes 1, 6 and 9 use the matching `video/cache/blender/<scene>/` images, including the labelled frames, the `raw/` frames, `meta.json` and the shared `video/cache/blender/data3d.npz`. Check the **Source** column of the build report. A missing, incomplete or differently timed render selects the 2-D fallback and prints a warning. A complete render requires all its source assets for compositing.

## Preparing speech separately

The current `meta.engine` is `kokoro`. It runs locally with voice `af_heart` at speed 1.08. The runtime lock already pins the package. For an existing video environment, the specific install command is `.venv-video/bin/python -m pip install kokoro-onnx==0.6.1`.

To prepare new audio, place `kokoro-v1.0.onnx` and `voices-v1.0.bin` from the [model-files-v1.1 release](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.1) in `video/cache/kokoro/`. Then run

```sh
.venv-video/bin/python video/tts.py
```

Setting `engine: say` under `meta` selects the macOS voice. For that engine, use `.venv/bin/python video/tts.py` in a regular macOS terminal outside the sandbox. Both engines cache one 22.05 kHz mono WAV per narration item. A change in speech duration can change the Blender timing keys.

## Preview and delivery

```sh
./video/make_video.sh --draft --no-blender
./video/make_video.sh --scenes s6_main,s8_decoy
```

Drafts use 960 × 540 at 15 fps. A scene selection retains storyboard order. Drafts go under `video/out/draft/` and selections under `selection/` in the respective output directory. Picture caches are separate for draft and full resolution and for Blender and 2-D. The build runs up to three scene workers with one single-threaded encoder each. It rechecks the streams and timing even when every picture is cached.

The 1920 × 1080, 30 fps files in `video/out/` are `tgml_final_narrated.mp4` and `tgml_final_silent_captioned.mp4`. The directory also holds `captions.srt`, `timing.csv`, `BUILD_REPORT.md` and a JPEG every two seconds in `review/`. The report records the scene sources, peak stage label counts, minimum ink heights, stream checks and measured audio lag. The compositor compares the encoded pictures in the two files, measures decoded audio offsets against the CSV and checks the decoded stage at 3 Hz for four-second holds. The motion check excludes the header, progress bar, captions and closing card, which starts with the final recording.

## Reading the pictures

- The six 2-D scenes span the 1,760 px stage. Each heading fades between 3.0 and 3.4 seconds. The stage allows eight short labels at once, including tags inside the 3-D footage. Numeric ticks and the angle key's single 0° label are exempt from the count. The overlay checks four words, 30 characters, bounds, collisions and a 34 px minimum ink height at design resolution. The current Blender labels meet the ink minimum natively. Check for `resized_tags = []` in the build report.
- Scene 1 uses the same tracked angles and 200 ms clock as the 3-D needle. The strip shows 25 consecutive windows of measured counts for 31 units, ordered by preferred direction. The highlighted column folds into a point. A smaller key in the heading band shows increasing angle counterclockwise in later scenes. Neither credit card shows a key.
- The animated model schematic retains the encoder, held-out 2-D code and decoder throughout scene 3. Input bars show real counts. The four code clouds use matching test rows from the prediction archive. Outlined decoder bars echo the target counts as an illustration. PHATE appears as a plain ring icon because its coordinates are absent from the archive. The three decision intervals illustrate the fixed margin.
- The training panels share a step counter. Each panel maintains equal scaling on its two axes. Motion interpolates the archived snapshots. Scene 5 shows the real split boundaries, illustrates block resampling and explicitly distinguishes the pilot result from the full run.
- In scene 6 the bars compare kNN errors for GRAE and the supervised autoencoder. The latter is the natural-coverage `sup` row's `knn` value in `h2_table2.json`. The bracket shows the information gap. A thin tick gives the Bayesian reference. The five dots are fold-specific metric gaps. Whiskers use the archived pooled intervals. Scene 7 keeps the paired C3 interval above the individual model bands. The small ring counts windows. Its dot positions are illustrative.
- In scene 8 the scatter matches 20 GRAE fits by fold and seed. Only the stops at 0, 16, 24 and 31 copies are measurements. The axes stay fixed while the dots move. Both colourings use the same held-out points from a single example. A white ring identifies the matching fold and seed during the move from 24 to 31 copies. Each benefit estimate appears before its connecting line. The final bracket connects the 31-copy result to the scrambled control.
- Scene 9 keeps the three verdicts visible during calibration and the second-animal and sleep vignettes. The repository address fades in with “The code is public” and stays until the last frame.

## Recording and captions

Place the silent MP4 at time zero in a 30 fps project. In `timing.csv`, record only rows with a caption index and an empty `part`, including caption 0. Read from `start_s` to `end_s` in seconds, preserving the pauses. A blank caption index marks a scene. A numbered part marks a display cue within the preceding audio row.

The video already includes 42 px captions. Long recordings split at sentence boundaries, with display changes aligned to nearby pauses when available. The SRT contains the same 57 display cues. Export the unchanged picture duration with 48 kHz stereo AAC.
