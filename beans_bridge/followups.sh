#!/bin/bash
# Run one group at a time to keep one Glimmer process resident.
set -euo pipefail
cd "$(dirname "$0")"
job() {
    local name=$1
    shift
    date -u "+%FT%TZ $name"
    if ! bash tools/python.sh "$@" >"cache/$name.log" 2>"cache/$name-err.log"; then
        tail -n14 "cache/$name-err.log"
        return 1
    fi
    tail -n5 "cache/$name.log"
}
for study in "$@"; do
    case "$study" in
    span)
        job span-beans span/read.py beans
        job span-grade span/grade.py beans
        ;;
    verify)
        job demo-data demo/examples.py
        job demo-offline demo/test_lookup.py
        job demo-live demo/test_lookup.py --live
        ;;
    speech)
        job compass-play compass/play.py
        job compass-score compass/grade.py
        job span-speech span/read.py speech
        job span-speech-grade span/grade.py speech
        ;;
    calibration)
        job counterparts-predict bridge/fresh.py counterparts/ratings
        job counterparts-grade counterparts/grade.py
        ;;
    contrast)
        for part in beans speech; do
            job opposite-"$part" opposite/invert.py "$part"
            job grade-opposite-"$part" opposite/evaluate.py "$part"
        done
        ;;
    orient-beans|orient-speech)
        part=${study#orient-}
        job orient-"$part" orient/readout.py "$part"
        job grade-orient-"$part" orient/grade.py "$part"
        ;;
    native)
        job native-test native/hear.py
        job native-grade native/grade.py
        ;;
    replica-beans|replica-esc)
        part=${study#replica-}
        job replica-"$part" replica/listen.py "$part"
        job grade-replica-"$part" replica/grade.py "$part"
        ;;
    synthesis)
        job sketch-programs bridge/choices.py "$PWD/sketch/programs"
        job sketch-sounds sketch/sounds.py build
        job sketch-lookup sketch/listen.py
        job sketch-grade sketch/grade.py
        ;;
    *) echo "Unknown study $study"; exit 1;;
    esac
done
date -u

