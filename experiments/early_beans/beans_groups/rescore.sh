#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
py="${PYTHON:-/home/george-vengrovski/Documents/projects/songmae-song-lab/.venv/bin/python}"
sha256sum -c locked.sha256
sha256sum -c responses.sha256
"$py" -I -B predict.py
sha256sum -c blind.sha256
"$py" -I -B evaluate.py > results.log
"$py" -I -B correction.py
"$py" -I -B extra_eval.py > extra.log
"$py" -I -B local.py
"$py" -I -B local_eval.py > local.log
"$py" -I -B inspect_groups.py > group.log
"$py" -I -B verify.py > checks.log
"$py" -I -B statistics_checks.py > statistics.log
"$py" -I -B secondary_checks.py > secondary.log
"$py" -I -B resolution.py > resolution.log
"$py" -I -B displays.py
sha256sum -c results.sha256
