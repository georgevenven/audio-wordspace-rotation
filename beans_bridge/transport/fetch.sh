#!/bin/bash
# Read-only revision of the public 960-hour wav2vec2 encoder used in ICRL.
set -euo pipefail
cd "$(dirname "$0")"/..
mkdir -p cache/transport
cd cache/transport
base='https://huggingface.co/facebook/wav2vec2-base-960h/resolve/22aad52d435eb6dbaf354bdad9b0da84ce7d6156'
for file in config.json preprocessor_config.json model.safetensors; do
    if [[ ! -f "$file" ]]; then
        curl --retry 3 --max-time 240 --fail --location --silent --show-error "$base/$file" -o "$file.part"
        mv "$file.part" "$file"
    fi
done
echo '8aa76ab2243c81747a1f832954586bc566090c83a0ac167df6f31f0fa917d74a  model.safetensors' | sha256sum --check
