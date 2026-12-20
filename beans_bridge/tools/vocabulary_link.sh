#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
g++ -std=c++17 -O3 -shared -fPIC -Wno-deprecated-declarations -I llama/include -I llama/ggml/include -I llama/vendor vocabulary.cpp -L build/bin -l llama -Wl,-rpath,'$ORIGIN/build/bin' -o vocabulary.so
