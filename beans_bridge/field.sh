#!/bin/bash
# Local batches only. See docs/field.md, docs/overlap.md and docs/field-metric.md.
set -euo pipefail
cd "$(dirname "$0")"
stage() {
    local name=$1
    shift
    date -u "+%FT%TZ starting $name"
    if ! bash tools/python.sh "$@" >"cache/$name.log" 2>"cache/$name-err.log"; then
        tail -n14 "cache/$name-err.log" | cut -c1-240
        return 1
    fi
    tail -n3 "cache/$name.log" | cut -c1-200
}
for phase in "$@"; do
    case "$phase" in
    overlap)
        stage field-overlap overlap/match.py
        ;;
    acoustic)
        stage field-wave field/waveform.py
        ;;
    neural)
        stage field-encode field/neural.py corpus
        stage field-measure field/locate_events.py corpus
        ;;
    names)
        stage field-dcase field/named.py
        stage field-list field/shortlist.py
        ;;
    prepare)
        stage field-questions field/pulses.py
        stage field-length bridge/token_check.py field/{pulse-jobs,dcase-jobs}
        ;;
    ask)
        stage field-read bridge/fresh.py field/{pulse-jobs,dcase-jobs}
        stage field-grade field/grade.py
        ;;
    timbre)
        stage timbre-read timbre/listen.py
        stage timbre-grade timbre/grade.py
        ;;
    ridges)
        stage ridge-read bridge/fresh.py ridges/question
        stage ridge-grade ridges/grade.py
        ;;
    switch)
        stage switch-play switch/play.py
        stage switch-grade switch/grade_locked.py
        ;;
    *) echo "Unknown step $phase"; exit 1;;
    esac
done
date -u
