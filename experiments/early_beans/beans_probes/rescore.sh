#!/usr/bin/env bash
# Local replay in the original scratch workspace. No LLM, encoder or network calls.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
python_bin="${PYTHON_BIN:-$HOME/Documents/projects/songmae-song-lab/.venv/bin/python}"
sha256sum --check --quiet locked.sha256
sha256sum --check --quiet responses.sha256
sha256sum --check --quiet blind.sha256
sha256sum --check --quiet findings.sha256
"$python_bin" -I -B predict.py
sha256sum --check --quiet blind.sha256
"$python_bin" -I -B evaluate.py
"$python_bin" -I -B diagnostics.py
"$python_bin" -I -B band_rule.py
"$python_bin" -I -B chart.py
"$python_bin" -I -B review.py
