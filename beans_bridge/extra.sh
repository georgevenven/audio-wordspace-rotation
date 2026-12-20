#!/bin/bash
# One model at a time. Keep the response ledgers and manifests between calls.
set -euo pipefail
cd "$(dirname "$0")"
stage() {
    local name=$1
    shift
    date -u "+%FT%TZ $name"
    if ! bash tools/python.sh "$@" >"cache/$name.log" 2>"cache/$name-err.log"; then
        tail -n12 "cache/$name-err.log"
        return 1
    fi
    tail -n3 "cache/$name.log"
}
for phase in "$@"; do
    case "$phase" in
        heads)
            stage head-exchange heads/experiment.py
            stage head-grade heads/grade.py
            ;;
        zero-inputs)
            test -f zero/release.sha256
            stage zero-encode zero/encode.py
            stage zero-measure zero/echo.py
            stage zero-text zero/prepare.py
            stage zero-length bridge/token_check.py zero/text/{zf-indiv,call-type,lifestage}
            stage zero-images zero/view.py prepare
            ;;
        zero)
            stage zero-read bridge/fresh.py zero/text/{zf-indiv,call-type,lifestage}
            stage zero-view zero/view.py run
            stage zero-grade zero/grade.py
            ;;
        *) echo "Unknown phase $phase"; exit 1;;
    esac
done
date -u
