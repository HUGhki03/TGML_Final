#!/bin/sh
# Keep analysis libraries out of the video runtime, including on a fresh clone.
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 LOKY_MAX_CPU_COUNT=1
.venv/bin/python -c 'from video.timing import schedule; schedule()'
.venv/bin/python video/make_data.py
export PYTHONPATH=.
exec .venv-video/bin/python video/build.py "$@"
