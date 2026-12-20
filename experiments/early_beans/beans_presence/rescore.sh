#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
py="${PYTHON:-/home/george-vengrovski/Documents/projects/songmae-song-lab/.venv/bin/python}"
"$py" -I -B score.py > summary.log
"$py" -I -B condition.py > condition.log
"$py" -I -B transfer/evaluate_transfer.py > transfer/results.log
"$py" -I -B rules.py > transfer/rules.log
"$py" -I -B verify.py
"$py" -I -B chart.py
if test -f outputs.sha256; then sha256sum -c outputs.sha256; fi
