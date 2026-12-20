#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 USE_TF=0 USE_FLAX=0 TOKENIZERS_PARALLELISM=false
project="$HOME/Documents/projects/songmae-song-lab/.venv/bin/python"
if [[ -n "${BRIDGE_PYTHON:-}" ]]; then
    runner="$BRIDGE_PYTHON"
elif [[ -x "$project" ]]; then
    runner="$project"
else
    runner=python3
fi
export PYTHONPATH="$PWD:$PWD/bridge"
libraries="$HOME/anaconda3/envs/mae/lib/python3.11/site-packages/nvidia"
if [[ -n "${BRIDGE_NVIDIA:-}" ]]; then
    libraries="$BRIDGE_NVIDIA"
fi
if [[ -d "$libraries" ]]; then
    export LD_LIBRARY_PATH="$(printf '%s:' "$libraries"/*/lib)${LD_LIBRARY_PATH:-}"
fi
exec "$runner" -B -u "$@"
