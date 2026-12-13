#!/usr/bin/env bash
set -eu

cd "$(dirname "$0")"
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --smoke ) ]]; then
    echo "Usage: $0 [--smoke]" >&2
    exit 2
fi
export PYTHONPATH="$PWD/src:$PWD"
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
export XDG_CACHE_HOME="$PWD/.cache/xdg"
export NUMBA_CACHE_DIR="$PWD/.cache/numba"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$NUMBA_CACHE_DIR"

run_step() {
    local name=$1 start=$SECONDS status=0
    shift
    "$@" || status=$?
    printf '%s: %ds (exit %d)\n' "$name" "$((SECONDS - start))" "$status"
    return "$status"
}

run_step pytest .venv/bin/pytest -q
for module in h1_audit h1_residuals h2_models_by_readouts h2_code_diagnostics x1_poisson_tuning_control x2_curvature h3_label_budget h4_titration h4_untuned_zscore s1_sensitivity; do
    if [[ -f "experiments/$module.py" ]]; then
        run_step "$module" .venv/bin/python "experiments/$module.py" "$@"
    else
        printf 'experiments/%s.py: missing\n' "$module"
    fi
done
