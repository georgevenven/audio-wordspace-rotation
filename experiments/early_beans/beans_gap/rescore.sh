#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
py="${PYTHON:-/home/george-vengrovski/Documents/projects/songmae-song-lab/.venv/bin/python}"
sha256sum -c inputs.sha256
sha256sum -c perch_inputs.sha256
sha256sum -c scoring.sha256
"$py" -I -B compare.py
(
    cd full
    sha256sum -c methods.sha256
    sha256sum -c fixed.sha256
    "$py" -I -B readout.py
    sha256sum -c blind.sha256
    "$py" -I -B evaluate.py
)
(
    cd four
    sha256sum -c methods.sha256
    sha256sum -c input.sha256
    "$py" -I -B predict.py
    sha256sum -c blind.sha256
    "$py" -I -B evaluate_four.py
    "$py" -I -B audit.py
)
(
    cd graph
    sha256sum -c plan.sha256
    sha256sum -c methods.sha256
    "$py" -I -B predict_graph.py
    sha256sum -c blind.sha256
    "$py" -I -B evaluate_graph.py
    "$py" -I -B verify.py
    "$py" -I -B axis.py
)
"$py" -I -B test_presence.py
"$py" -I -B chart.py
sha256sum -c results.sha256
