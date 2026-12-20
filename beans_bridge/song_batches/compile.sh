#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/../tools
g++ -std=c++17 -O3 -shared -fPIC -Wno-deprecated-declarations \
    -I llama/include -I llama/ggml/include -I llama/vendor ../song_batches/audit.cpp \
    -L build/bin -l llama -l ggml-base -Wl,-rpath,'$ORIGIN/../tools/build/bin' -o ../song_batches/prefix.so
