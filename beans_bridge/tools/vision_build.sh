#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$PWD/build-tools/cmake/data/bin:/usr/local/cuda-12.3/bin:$PATH"
cmake -S llama -B build -DLLAMA_BUILD_MTMD=ON
cmake --build build --target mtmd -j 4
