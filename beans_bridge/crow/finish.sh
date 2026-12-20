#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
bash tools/python.sh crow/verify_signal.py
bash tools/python.sh crow/evidence.py render neural
bash tools/python.sh crow/questions.py render neural swapped
bash tools/python.sh bridge/fresh.py crow/runs/{render,neural,swapped} 2>cache/glimmer-crow2.stderr.log
bash tools/python.sh crow/score.py
