#!/usr/bin/env bash
# Full score replay from compact evidence. No model access or network required.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 USE_TF=0 USE_FLAX=0
python_bin="${PYTHON_BIN:-python3}"
if [[ -z "${PYTHON_BIN:-}" && -x "$HOME/Documents/projects/songmae-song-lab/.venv/bin/python" ]]; then
    python_bin="$HOME/Documents/projects/songmae-song-lab/.venv/bin/python"
fi
if [[ "$#" -gt 1 || ( "$#" == 1 && "$1" != "--official" ) ]]; then
    printf 'Usage: bash rescore.sh [--official]\n' >&2
    exit 2
fi
"$python_bin" -I -B verify.py
if [[ "${1:-}" == "--official" ]]; then
    "$python_bin" -I -B - <<'PY'
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
from make_cases import make
from common import read
from prompts import create
assert make()==read('cases.json')
assert all((Path('inputs')/(k+'.txt')).read_text()==text for k,text in create().items())
print('Recreated 96 scene allocations from pinned release and all four prompts.')
PY
fi
"$python_bin" -I -B decode.py
"$python_bin" -I -B evaluate.py
"$python_bin" -I -B diagnose.py
"$python_bin" -I -B binding.py
"$python_bin" -I -B presentation.py
"$python_bin" -I -B verify.py
