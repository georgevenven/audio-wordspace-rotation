#!/bin/bash
# Standalone CUDA setup for the live five-vector demo. No network service is started.
set -euo pipefail
cd "$(dirname "$0")"
commit=$(cat ../sources/llama_sha.txt)
test "$commit" = 76559a2ae2a098a09386e04b0a36d6bce6d0f2d7
if [[ ! -e llama.tar.gz ]]; then
    curl -fL --retry 3 "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$commit" -o llama.tar.gz.part
    mv llama.tar.gz.part llama.tar.gz
fi
printf '%s  %s\n' 6f5a901137721ee500f35de0d08d84f26074767746fc8638e4718a5984b8bd73 llama.tar.gz | sha256sum --check --strict
if [[ ! -e llama ]]; then
    mkdir llama
    tar -xzf llama.tar.gz -C llama --strip-components=1
fi
test -f llama/gguf-py/gguf/quants.py
mkdir -p ../models
export PATH="$PWD/build-tools/cmake/data/bin:/usr/local/cuda-12.3/bin:$PATH"
gpu="89"
if [[ -n "${ARCH:-}" ]]; then gpu="$ARCH"; fi
cmake -S llama -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$gpu" \
  -DGGML_CUDA=ON -DGGML_CUDA_FA_QUANTS="f16-f16" -DGGML_NATIVE=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF -DBUILD_SHARED_LIBS=ON \
  -DGGML_CCACHE=OFF -DLLAMA_BUILD_COMMON=OFF
cmake --build build --target llama -j 4
bash vector_link.sh

