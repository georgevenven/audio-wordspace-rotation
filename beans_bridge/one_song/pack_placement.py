"""Create and re-run the compact continuous-frame example on the local CPU."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import numpy as np
from common import ROOT, H, check, freeze, jread, hashfile
from tools.packet import save

sys.path[:0] = [str(ROOT/k) for k in ('syllables','isometry')]
from rotation import GAIN, WORDS, F as PILOT, CACHE
from vectors import MODEL

HERE = ROOT/'one_song'
BANK = ROOT/'song_vocabulary'
ZIP = 'one-song-rotation'
CHECK = 'Z1'


def make():
    check(PILOT/'geometry.sha256')
    check(PILOT/'inputs.sha256')
    check(BANK/'design.sha256')
    source = jread(PILOT/'rotations.json')[CHECK]
    latest = jread(BANK/'measurements.json')[CHECK]
    p = BANK/(CHECK+'.npz')
    assert hashfile(p) == latest['sha']
    witnesses = np.unique(np.r_[np.arange(0,1000,125),999,source['anchors'][:3]])
    with np.load(CACHE/(CHECK+'.npz')) as stored, np.load(PILOT/'songmae.npz') as audio:
        slots = stored['full']
        assert H(slots.tobytes())==source['slots']['full']
        target = io.BytesIO()
        np.savez(target,frames=audio[CHECK],words=np.load(PILOT/'words.npy'),control_rows=slots[witnesses],
                 nearest=np.load(p)['full_id'][:1000])
    record = dict(clip=CHECK, frame_ms=5, anchors=source['anchors'], target_norm=GAIN,
                  words=WORDS, word_ids=latest['words'], witnesses=witnesses.tolist(), slots=source['slots']['full'])
    from ask_song import prompt
    members = {'inputs.npz':target.getvalue(), 'record.json':json.dumps(record,indent=2).encode()+b'\n',
               'bare.txt':prompt(True).encode(), 'clock.txt':prompt(False).encode()}
    paths = {'example.py':HERE/'example.py', 'README.md':HERE/'ROTATION.md',
             'song_frames.py':ROOT/'isometry/song_frames.py', 'linear.py':ROOT/'isometry/linear.py'}
    members.update({k:f.read_bytes() for k,f in paths.items()})
    save(ZIP,members)
    package = ROOT/'release'/(ZIP+'.zip')
    with tempfile.TemporaryDirectory(dir=ROOT/'cache') as tmp:
        with zipfile.ZipFile(package) as archive:
            archive.extractall(tmp)
        cwd = Path(tmp)/ZIP
        env = os.environ.copy()
        env.pop('PYTHONPATH',None)
        cmd = [sys.executable,'-B','-s','example.py']
        out = subprocess.check_output(cmd, cwd=cwd, env=env, text=True)
        print(out)
        assert 'All 24-name choices agree' in out
        if '--complete' in sys.argv:
            env['PYTHONPATH'] = str(ROOT/'tools/llama/gguf-py')
            q = subprocess.check_output([*cmd,'--gguf',str(ROOT/'models'/MODEL)],cwd=cwd,env=env,text=True)
            assert 'Full-table nearest IDs reproduced 1000 / 1000' in q
            print(q)
            out = q
        if '--seal' in sys.argv:
            assert '--complete' in sys.argv
            check(BANK/'geometry.sha256')
            result = HERE/'standalone.txt'
            result.write_text(out)
            freeze(HERE/'placement.sha256', [*paths.values(),result,package,HERE/'pack_placement.py',
                       ROOT/'tools/packet.py',PILOT/'inputs.sha256',BANK/'geometry.sha256'])


if __name__=='__main__':
    make()
