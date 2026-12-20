#!/usr/bin/env bash
# Recompute decisions and metrics from saved ratings. No model calls.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 USE_TF=0
python_bin="${PYTHON_BIN:-$HOME/Documents/projects/songmae-song-lab/.venv/bin/python}"
"$python_bin" -I -B verify.py
"$python_bin" -I -B predict.py
sha256sum --check --quiet blind.sha256
if [[ "${1:-}" == "--official" ]]; then
    "$python_bin" -I -B join_fixed.py
    "$python_bin" -I -B shortcut_labels.py
fi
"$python_bin" -I -B analyze.py
"$python_bin" -I -B diagnose.py
"$python_bin" -I -B same_sum.py
"$python_bin" -I -B chart.py
"$python_bin" -I -B verify.py
