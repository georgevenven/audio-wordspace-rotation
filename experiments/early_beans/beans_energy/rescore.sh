#!/usr/bin/env bash
# Re-evaluate the saved replies only. The optional official join uses the original workspace.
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
"$python_bin" -I -B decode.py
if [[ "${1:-}" == "--official" ]]; then
    "$python_bin" -I -B join.py
fi
"$python_bin" -I -B align_extra.py
"$python_bin" -I -B analyze.py
"$python_bin" -I -B diagnose.py
"$python_bin" -I -B sensitivity.py
"$python_bin" -I -B read_patterns.py
"$python_bin" -I -B motif_score.py
"$python_bin" -I -B local_repeat_score.py
"$python_bin" -I -B natural_score.py
"$python_bin" -I -B chart.py
"$python_bin" -I -B verify.py
