"""Strict builder. One file per call. No access to candidate sets or to acoustic similarities."""
from common import *
from carrier import unit,B
import numpy as np
SERIES={k:v for k,v in T4.items() if k not in ['dcase','gibbon']}
SERIES['zebra']='zebra-4way'
PARTS={'SongMAE':1536,'AVES':768,'BirdAVES':1024,'Dasheng':768,'Perch':1536}
def average(f,cache,key='z'):
    with np.load(ROOT/'cache'/cache/(f+'.npz')) as data:
        assert 'l' not in data and 'labels' not in data
        h=data[key].astype('f')
    if h.ndim==2:return unit(h.mean(0))
    # Combine three fixed, unlabelled AVES layers.
    assert h.ndim==3 and len(h)==3
    return unit(unit(h.mean(1)).mean(0))
def single(f):
    # Every model saw the original clip up to the 10 s cap. Use the full context within this prefix.
    parts=[average(f,k) for k in ('t4song','aves-base-all','birdaves-biox-large','t4dash')]
    parts.append(average(f,'t4','e'))
    assert all(v.shape==(d,) for v,d in zip(parts,PARTS.values()))
    return unit(np.concatenate(parts))
def paths():
    return sorted({Path(p).stem for t in SERIES.values() for r in jread(D/(t+'.json')) for p in r['paths']})
def main():
    files=paths()
    table=np.stack([single(f) for f in files])
    assert table.shape==(946,5632) and np.all(np.isfinite(table))
    assert np.allclose(np.linalg.norm(table,axis=1),1.)
    dest=B/'codes.npz'
    if dest.exists():
        with np.load(dest) as d:
            assert np.array_equal(d['sources'],files)
            assert np.array_equal(table,d['codes'])
    else:np.savez(dest,sources=np.array(files),codes=table)
    freeze(B/'codes.sha256',[Path(__file__),dest,ROOT/'docs/induction.md',B/'carrier.py',T/'songstates.py',T/'aves.py',
        ROOT/'bridge/song.py',ROOT/'sequence/features.py',ROOT/'bridge/perch.py',*[D/(t+'.json') for t in SERIES.values()]])
    print(table.shape,'audio vectors, no clip pair or answer comparisons')
if __name__=='__main__':main()

