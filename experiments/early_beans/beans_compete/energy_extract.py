"""Compute energy changes before peak normalization from the exact stored excerpts."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

import librosa
import numpy as np
from scipy import signal
import soundfile as sf

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
sys.path.insert(0, str(BASE/'beans_groups'))
from features import path_map

FILTERS = [signal.butter(6, freq, btype=kind, fs=16000, output='sos') for kind,freq in
           [('highpass',1000.), ('bandstop',[1000.,2000.]), ('bandstop',[2000.,4000.]), ('lowpass',4000.)]]


def compute(args):
    row, filename, is_ref = args
    assert sha256(filename.read_bytes()).hexdigest() == filename.stem
    with sf.SoundFile(filename) as f:
        assert f.samplerate == 32000 and f.channels == 1
        x = f.read(10*f.samplerate, dtype='float32', always_2d=True).mean(axis=1)
    x = librosa.resample(x, orig_sr=32000, target_sr=16000)
    if is_ref:
        start = round(row['start']*16000)
        n = round(row['duration']*16000)
    else:
        start = row['offset']
        n = row['samples']
    y = x[start:start+n]
    y = (y / max(abs(y).max(),1e-12) * .8).astype('float32')
    assert sha256(y.tobytes()).hexdigest() == row['digest']
    power = (y.astype(float)**2).sum()
    removed = [float(1 - (signal.sosfiltfilt(sos,y)**2).sum()/power) for sos in FILTERS]
    return dict(path=row['path'], digest=row['digest'], removed=removed)


def main():
    refs = json.loads((BASE/'beans_probes/facts.json').read_text())[480:]
    data = json.loads((ROOT/'evidence.json').read_text())
    files = path_map()
    args = [(row,files[row['path']],i<128) for i,row in enumerate(refs+data)]
    assert len(refs) == 128 and len(data) == 270
    compute(args[0])
    with ThreadPoolExecutor(max_workers=5) as pool:
        out = list(pool.map(compute,args))
    obj = dict(reference=out[:128], test=out[128:])
    (ROOT/'energy_input.json').write_text(json.dumps(obj,allow_nan=False,separators=(',',':'))+'\n')
    print('Verified all',len(out),'excerpt digests and computed',4*len(out),'energy changes.')


if __name__ == '__main__':
    main()
