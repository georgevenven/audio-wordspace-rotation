#!/bin/bash
# Independent research experiments on Glimmer. Confirm the input manifests at every stage.
set -euo pipefail
cd "$(dirname "$0")"
stage() {
    local label=$1
    shift
    date -u "+%FT%TZ $label"
    if ! PYTHONHASHSEED=0 bash tools/python.sh "$@" >"cache/$label.log" 2>"cache/$label-err.log"; then
        tail -n12 "cache/$label-err.log" | cut -c1-205
        return 2
    fi
    tail -n4 "cache/$label.log" | cut -c1-220
}
for item in "$@"; do
    case "$item" in
        facts)
            stage survey-facts bridge/fresh.py survey/facts
            stage survey-property survey/facts.py decode
            ;;
        names)
            stage survey-translate bridge/choices.py "$PWD"/survey/{translator,neighbors,environment}
            ;;
        ocean)
            stage survey-ocean bridge/choices.py "$PWD/survey/ocean"
            ;;
        pitch)
            stage extremes-read bridge/fresh.py extremes/jobs
            stage extremes-grade extremes/grade.py
            ;;
        *)
            echo "Unknown experiment $item"
            exit 2
            ;;
    esac
done
date -u
