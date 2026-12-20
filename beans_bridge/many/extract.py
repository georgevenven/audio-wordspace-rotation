"""SongMAE only, without the scientific-name labels or any speech, classifier or decoder outputs."""
from common import *
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.signal import resample_poly
from song import load,setup,spec,embed
import time

F=ROOT/'many'
DATA=ROOT/'survey/unseen-species-sci.json'


def pcm(x,sr):
    if sr!=16000:x=resample_poly(x,16000,sr)
    return H(np.clip(np.rint(x.astype('d')*32768),-32768,32767).astype('<i2').tobytes())


def previous():
    out=defaultdict(list)
    for tag in ['crow','otter','unseen','zebra']:
        t=T4[tag] if tag!='zebra' else 'zebra-4way'
        files={Path(n).name for r in jread(D/(t+'.json')) for n in r['paths']}
        for item in sorted(files):
            p=locate(item)
            assert hashfile(p)==p.stem
            y,sr=load(p,cap=10)
            out[pcm(y,sr)].append(tag)
    return out


def rows():
    release=jread(DATA)
    rec={}
    by_shard=defaultdict(list)
    for k in sorted(release):
        r=release[k]
        if r['audio'] in rec:continue
        rec[r['audio']]=k
        by_shard[r['source']].append((r['audio'],k))
    assert len(rec)==1246
    for j,pairs in sorted(by_shard.items()):
        with np.load(ROOT/'cache/survey/clips'/str(j)/'waveforms.npz',allow_pickle=False) as f:
            for key,name in pairs:
                x=f[name]
                assert H(x.tobytes())==key and release[name]['rate']==16000
                yield key,x


def prep(row):
    key,x=row
    z=spec(x,16000)
    if z.shape[1]%1000==1:z=z[:,:-1]
    assert z.shape[0]==128 and 0<z.shape[1]<=2000
    return key,pcm(x,16000),z


def main():
    check(ROOT/'survey/release.sha256')
    check(ROOT/'proof/export.sha256')
    start=time.monotonic()
    prev=previous()
    print('Previous raw PCM hashes',len(prev),round(time.monotonic()-start,1))
    seen={};all_pcm={}
    network=setup()
    bank={}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,(k,p,field) in enumerate(pool.map(prep,rows()),1):
            if p in prev:seen[k]=prev[p]
            all_pcm[k]=p
            parts=[field[:,a:a+1000] for a in range(0,field.shape[1],1000)]
            if len(parts)==2 and parts[1].shape[1]==1000:
                codes=embed(network,np.stack(parts),decoder=False).reshape(-1,1536)
            else:
                codes=np.concatenate([embed(network,y[None],decoder=False).reshape(-1,1536) for y in parts])
            assert codes.shape==(field.shape[1],1536) and np.isfinite(codes).all()
            v=codes.mean(0)
            assert np.linalg.norm(v)>1.e-8
            bank[k]=v/np.linalg.norm(v)
            if i%100==0 or i==1246:print(i,'of 1246',round(time.monotonic()-start,1),'seconds')
    ids=sorted(bank)
    data=np.stack([bank[k] for k in ids])
    assert len(ids)==1246
    path=F/'features.npz'
    if path.exists():
        with np.load(path) as f:
            np.testing.assert_array_equal(ids,f['ids'])
            np.testing.assert_array_equal(data,f['x'])
    else:np.savez(path,ids=ids,x=data)
    print('Previously seen at 16 kHz',len(seen),'unique PCM',len(set(all_pcm.values())))
    save(F/'overlap.json',dict(previous=seen,pcm=all_pcm,revision=MODEL_REV),True)
    freeze(F/'features.sha256',[path,F/'overlap.json',ROOT/'bridge/song.py',ROOT/'docs/more-keys.md',
           ROOT/'survey/release.sha256',ROOT/'proof/export.sha256',DATA,Path(__file__)])


if __name__=='__main__':main()
