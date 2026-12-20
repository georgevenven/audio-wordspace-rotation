#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
date -u
bash tools/python.sh bridge/fresh.py catalog/dictionary >cache/dictionary.log 2>cache/dictionary-err.log
bash tools/python.sh catalog/combine.py
bash tools/python.sh catalog/grade.py taxonomy >cache/catalog-grade.log 2>&1 || tail -n10 cache/catalog-grade.log
bash tools/python.sh catalog/embeddings.py >cache/catalog-emb.log 2>cache/catalog-emb-err.log
bash tools/python.sh catalog/grade.py vector
date -u

