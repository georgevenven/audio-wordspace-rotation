#!/bin/bash
# Run the independent experiments manually, one Glimmer process at a time.
set -euo pipefail
cd "$(dirname "$0")"
stage() {
    local name=$1
    shift
    date -u "+%FT%TZ starting $name"
    if ! bash tools/python.sh "$@" >"cache/$name.log" 2>"cache/$name-err.log"; then
        tail -n12 "cache/$name-err.log" | cut -c1-240
        return 1
    fi
    tail -n3 "cache/$name.log" | cut -c1-215
}
for phase in "$@"; do
    case "$phase" in
    portable)
        BRIDGE_PYTHON="$PWD/cache/live-demo-env/bin/python" bash cache/clean-replay/five-sounds/tools/python.sh \
            demo/test_lookup.py --live >cache/portable-live.log 2>&1 || { tail -n14 cache/portable-live.log; exit 2; }
        tail -n6 cache/portable-live.log
        ;;
    twins)
        stage twins bridge/fresh.py twins/four twins/two
        stage twins-grade twins/grade.py
        ;;
    arcs)
        stage arcs-read bridge/fresh.py arcs/examples arcs/names
        stage arcs-lock arcs/resolve.py
        ;;
    field)
        # Both arc ledgers must be locked before opening the detector keys.
        test -f arcs/locked.sha256
        bash field.sh ask
        stage arcs-grade arcs/assess.py
        ;;
    transport)
        stage transport transport/read.py
        stage transport-grade transport/grade.py
        ;;
    *) echo "Unknown experiment $phase"; exit 1;;
    esac
done
date -u
