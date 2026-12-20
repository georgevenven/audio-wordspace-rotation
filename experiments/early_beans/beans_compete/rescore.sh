#!/usr/bin/env bash
# Replay the saved evidence and replies locally, with optional metadata lookup.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 USE_TF=0 USE_FLAX=0
python_bin="${PYTHON_BIN:-python3}"
if [[ -z "${PYTHON_BIN:-}" && -x "$HOME/Documents/projects/songmae-song-lab/.venv/bin/python" ]]; then
    python_bin="$HOME/Documents/projects/songmae-song-lab/.venv/bin/python"
fi
if [[ "$#" -gt 1 || ( "$#" == 1 && "$1" != "--official" ) ]]; then
    printf 'Usage: bash rescore.sh [--official]\n' >&2
    exit 2
fi
"$python_bin" -I -B verify.py
"$python_bin" -I -B predict.py
if [[ "${1:-}" == "--official" ]]; then
    "$python_bin" -I -B join.py
    "$python_bin" -I -B source_check.py
fi
"$python_bin" -I -B analyze.py
"$python_bin" -I -B details.py
"$python_bin" -I -B pitch_matches.py
"$python_bin" -I -B date_audit.py "$@"
"$python_bin" -I -B energy.py
"$python_bin" -I -B chart.py
"$python_bin" -I -B verify.py
