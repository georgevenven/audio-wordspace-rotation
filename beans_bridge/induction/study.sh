#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
for action in check_synthetic run rescore; do
    date -u "+%FT%TZ starting induction-$action"
    bash tools/python.sh "induction/$action.py" >"cache/induction-$action.log" 2>"cache/induction-$action-err.log"
    tail -n 5 "cache/induction-$action.log"
done
date -u

