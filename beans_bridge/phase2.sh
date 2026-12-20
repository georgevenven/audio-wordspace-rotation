#!/bin/bash
# One sequential local run. All prompts were frozen without reading the reference answers.
set -euo pipefail
cd "$(dirname "$0")"
bash tools/python.sh bridge/fresh.py instruments/runs/{snr,snr_neural} transfer/{description,zebra}/{text,neural,direct,mismatch} presence/runs/names transfer/behavior/{text,neural,direct,mismatch}
