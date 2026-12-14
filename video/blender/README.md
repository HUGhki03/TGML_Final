# Blender scene backgrounds

From the repository root, use the two environments and audio cache described in
[the video build instructions](../README.md). The analysis inputs are the NWB
recording, `results/full/h2_predictions.npz` and `results/full/numbers.tex`.

```sh
video/blender/render_all.sh
```

The wrapper runs the analysis export in `.venv`, then runs Cycles and the
label pass in `.venv-video`. Defaults are CPU, seven single-threaded workers, 1080p,
eight samples per pixel and OpenImageDenoise. The optional outlook follows
both required scenes. Set `SKIP_OUTLOOK=1` to build just the first two.
For a GPU rebuild on a machine with a supported Cycles device, run

```sh
video/blender/render_all.sh --device GPU --workers 1 --force
```

## Updating the labels

Each scene in `video/cache/blender/` has a `raw/` copy of the Cycles frames.
The compositor reads the labelled `frame_00000.png` sequence one level up.
The two passes publish separate completion markers. The top-level
`meta.json` contains `"labels": true`, the timeline key and both render keys.
Running the default build after editing only `labels.py` reuses current raw
frames. To explicitly repeat the label pass on all three scenes, run

```sh
video/blender/render_all.sh --labels-only
```

For just one scene, run

```sh
.venv-video/bin/python video/blender/render.py --scene s6_main --labels-only
```

This mode skips the analysis export and never starts Blender. It needs a
complete raw set matching the data, camera, timing, resolution and sample
settings. Repeat any custom `--height`, `--device` and `--samples` arguments
from the original render. Each pass reads the raw pixels afresh, so repeated
edits never accumulate text. Use the same Python environment for identical
font rasterization across passes.

## Previews and review

For a quick look before a full build, run

```sh
.venv/bin/python video/blender/make_data3d.py
.venv-video/bin/python video/blender/render.py --scene s1_hook --preview 24
.venv-video/bin/python video/blender/render.py --scene s6_main --preview 24
.venv-video/bin/python video/blender/render.py --scene s9_outlook --preview 24
```

Previews go to `video/cache/blender/preview/` and leave full footage intact.
The scene names are `s1_hook`, `s6_main` and `s9_outlook`. A partial run such
as `--frames 300:330` writes frames 300 through 329 in the full scene directory
and invalidates both completion markers. A full run republishes `meta.json` only
after all frames are present and the inputs and timing are still current.
Unchanged, complete scenes are reused. Each scene comes from the shared
caption schedule, so a changed voice track can change the frame count.
Regenerate the audio first if the script and its durations disagree.
Build the final video after the desired scene caches are complete.

Run the geometry, timing and image checks from the repository root with

```sh
PYTHONPATH=src:. .venv/bin/pytest -q tests/test_video_blender.py
.venv/bin/python video/blender/review.py --all-frames
```

The pure geometry checks work without Blender. The remaining checks use
the available local recording, predictions, audio or rendered frames.
The Blender import check skips in the analysis environment. The review script
checks the padding, text against the underlying geometry and collisions, then
writes 24 evenly spaced stage views per scene to
`video/cache/blender/qa/<id>_labels.jpg`. Omit `--all-frames` to check just
the frames in the sheets.

## Reading the shots

The opening uses training-only PC axes and preferred directions. Nearby units
sit on separate concentric tracks at their true directions. Pillar height above
the base follows the square root of each 200 ms count. The arrow, its trail and
the highlighted PC state use one continuous clock through the looping clip.
The short grey end is the tail. Both the lit blade and the dim pillars use
value shading to preserve their head-direction hues.

In the main shot every held-out point remains at its archived position up to a
rigid orientation and common camera scale. The tube uses the post-hoc X2
conditional mean. The twelve beads mark equal head-angle steps. The periodic
integral of speed maps the tube to a circle of equal length. Gold arcs span the
remaining angular offsets after rigid alignment. These illustrative offsets
use the twelve landmarks. The reported test errors come from the project's
separate readout analysis. In the final pair, recorded activity is on the left
and the symmetrized population is on the right.

In the outlook the recorded curve returns next to the evenly ticked compass.
The dashed outline below the recorded points is a proposed second animal.
It contains no observations. The needle and its trail fade during the sleep
cue. No sleep recording is plotted. Only the measured ring remains on the
left for the closing hold. All three face-on references put amber at three
o'clock and rose at twelve.

Cycles traces the stage at the output pixel density. A glow is added inside
the stage before padding to the full frame with the shared background colour.
All frames are rendered at the timeline rate. Scene dissolves combine two
exposures at the same instant. The label pass projects each object's 3-D
anchor through the same orthographic camera and adds a fixed pixel offset.
Pillow draws the lettering in Helvetica Neue with a DejaVu Sans fallback.
The video compositor adds headings, the right column, captions and credits.
