"""Unlabelled test waveforms of the two detection corpora, with no output keys opened."""
from common import *
import numpy as np
from pathlib import Path
Z=ROOT/'zero'
J=ROOT/'overlap'
SUBSET=ROOT/'cache/zero/subset'
SETS={'gibbon':('gibbons',9600,38400,18560),'dcase':('dcase',16000,32000,13688)}


def batches(name,partial=0):
    task,rate,length,total=SETS[name]
    if not partial:check(Z/'release.sha256')
    count=0
    for j in reversed(range(31)):
        if partial and j<31-partial:break
        folder=SUBSET/str(j)
        meta=jread(folder/'view.json')
        items=[r for r in meta['rows'] if r['task']==task]
        assert all(r['rate']==rate and r['frames']==length for r in items)
        with np.load(folder/'waveforms.npz',allow_pickle=False) as w:
            data=np.stack([w[r['key']] for r in items])
        assert data.shape==(len(items),length) and data.dtype==np.float32
        assert all(H(x.tobytes())==r['audio'] for r,x in zip(items,data,strict=True))
        count+=len(items)
        yield [r['key'] for r in items],data
    if not partial:assert count==total


def queries(name):
    n=3 if name=='gibbon' else 4
    paths={}
    for r in jread(D/(T4[name]+'.json')):
        files=r['paths']
        assert len(files) in [n+1,n+2]
        for i,p in enumerate(files):
            role='support' if i<n else ('query' if i==len(files)-1 else 'background')
            paths.setdefault(p,set()).add(role)
    return paths

