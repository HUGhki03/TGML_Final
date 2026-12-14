#!/bin/bash
# Rebuild the project-side data before entering the isolated Blender runtime.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ " $* " != *" --labels-only "* ]]; then
    .venv/bin/python video/blender/make_data3d.py
fi
for scene in s1_hook s6_main s9_outlook; do
    if [[ "$scene" == s9_outlook && "${SKIP_OUTLOOK:-0}" == 1 ]]; then
        continue
    fi
    .venv-video/bin/python video/blender/render.py --scene "$scene" "$@"
done
