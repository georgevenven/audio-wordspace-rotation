#!/bin/bash
# One Glimmer process at a time. A task can be resumed against its input manifest.
set -euo pipefail
cd "$(dirname "$0")"
run_experiment() {
    local job=$1
    shift
    date -u "+%FT%TZ starting $job"
    bash tools/python.sh "$@" >"cache/$job.log" 2>"cache/$job-err.log"
    tail -n 4 "cache/$job.log"
}
# A failed statistics script must not drop the next experiment.
run_summary() {
    local name=$1
    shift
    date -u "+%FT%TZ scoring $name"
    if ! bash tools/python.sh "$@" >"cache/$name.log" 2>&1; then
        echo "Check cache/$name.log"
    fi
    tail -n 6 "cache/$name.log"
}
run_experiment part1-captions bridge/caption_run.py scenes/structure/captions meaning/t1-caption
run_summary scenes-grade scenes/grade.py
run_summary scenes-paired scenes/paired.py
run_summary meaning-grade-t1 meaning/grade.py t1-caption
date -u

