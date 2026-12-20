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
run_experiment lexicon-run lexicon/bind.py
run_summary lexicon-score lexicon/score.py
run_experiment vision-run vision/experiment.py run
run_summary vision-score vision/score.py
run_experiment sequence-run sequence/ratings.py
run_summary sequence-score sequence/grade.py
run_experiment salience-run bridge/fresh.py salience/glimmer
run_summary salience-score salience/grade.py
run_experiment aligned-run bridge/fresh.py instruments/runs/crow_aligned meaning/general/{notes,summary,shuffle,single,mismatch}
run_summary aligned-grade meaning/grade.py general
run_experiment triads-run anchors/triads.py
run_experiment pitch-run bridge/fresh.py pitch/runs/selector
run_summary pitch-score pitch/score.py
run_summary triads-score anchors/score.py
run_experiment scenes-run bridge/fresh.py scenes/attributes/{prior,measured} scenes/temporal/glimmer scenes/structure/{numbers,list}
run_experiment part1-captions bridge/narrator.py scenes/structure/captions meaning/t1-caption
run_summary scenes-grade scenes/grade.py
run_summary scenes-paired scenes/paired.py
run_summary meaning-grade-t1 meaning/grade.py t1-caption
date -u

