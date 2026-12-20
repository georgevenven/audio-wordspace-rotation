#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
date -u
bash tools/python.sh bridge/fresh.py meaning/calls/{full,acoustic,names} meaning/behavior >cache/calls.log 2>cache/calls-err.log
bash tools/python.sh meaning/grade.py calls behavior >cache/grade-wide.log 2>&1 || tail -n10 cache/grade-wide.log
bash tools/python.sh bridge/caption_run.py meaning/t2-captioning >cache/part2-captions.log 2>cache/part2-captions-err.log
bash tools/python.sh meaning/grade.py t2-captioning
date -u

