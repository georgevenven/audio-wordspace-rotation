"""Recover anonymized frozen embeddings only. No task membership, class logits or answers."""
from pathlib import Path
import json,sys
import numpy as np

ROOT=Path(__file__).resolve().parent
GAP=ROOT.parent/'beans_gap'
PRES=ROOT.parent/'beans_presence'
def read(path):return json.loads(path.read_text())
def path_map():
    paths={}
    for folder in [PRES,PRES/'transfer']:
        for x in read(folder/'manifest.json'):
            paths[x['path']]=folder/'cache'/Path(x['path']).name
    for folder in [GAP/'full',GAP/'four']:
        for x in read(folder/'extra.json'):
            paths[x]=folder/'cache'/Path(x).name
    assert len(paths)==3733
    return paths
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)
def perch():
    z=np.load(GAP/'full/embeddings.npz')
    vals=dict(zip(z['paths'],z['vectors'],strict=True))
    extra=read(GAP/'four/extra.json')
    mute={};dig={}
    for folder in [PRES,PRES/'transfer',GAP/'graph']:
        with np.load(folder/'vectors.npz') as q:
            paths=q['paths'] if 'paths' in q else [r['path'] for r in read(folder/'manifest.json')]
            mute.update(zip(paths,q['silent'],strict=True))
    for a in range(0,len(extra),8):
        with np.load(GAP/'four/outputs'/f'{a//8:04}.npz') as q:
            paths=q['paths']
            assert list(paths)==extra[a:a+8]
            v=q['emb'].astype(float)
            owner=q['owner']
            blind=unit(np.array([v[owner==j].mean(axis=0) for j in range(len(paths))]))
            vals.update(zip(paths,blind,strict=True))
            mute.update(zip(paths,q['silent'],strict=True))
            dig.update(zip(paths,q['sha'],strict=True))
    order=sorted(vals)
    assert len(order)==3733 and set(order)==set(mute)==set(path_map())
    x=np.stack([vals[p] for p in order])
    assert np.max(abs(np.linalg.norm(x,axis=1)-1))<1e-6
    np.savez(ROOT/'perch.npz',paths=order,silent=[mute[p] for p in order],X=x)
    print('Perch',x.shape,'silent',sum(mute.values()))
def song():
    z=np.load(ROOT/'perch.npz')
    paths=z['paths']; mute=z['silent']
    vals={};silent={}
    for folder in [PRES,PRES/'transfer',GAP/'graph',ROOT]:
        with np.load(folder/'vectors.npz') as f:
            names=f['paths'] if 'paths' in f else [r['path'] for r in read(folder/'manifest.json')]
            vals.update(zip(names,f['neural'],strict=True))
            silent.update(zip(names,f['silent'],strict=True))
    assert len(vals)==len(paths) and np.array_equal(mute,[silent[p] for p in paths])
    x=np.stack([vals[p] for p in paths]).astype(float)
    weighted=unit(x-x[~mute].mean(0))*np.sqrt([.50,.24,.13,.13])[None,:,None]
    x=weighted.reshape(len(x),-1)
    assert np.max(abs(np.linalg.norm(x,axis=1)-1))<1e-6
    np.savez(ROOT/'song.npz',paths=paths,silent=mute,X=x)
    print('SongMAE',x.shape)
if __name__=='__main__':
    perch()
    if (ROOT/'vectors.npz').is_file():song()
