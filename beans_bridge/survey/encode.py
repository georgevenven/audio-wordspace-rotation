"""Compute only waveform-dependent features. The release keys never reach the models."""
from common import *
from collect import SUBSET,A
from registry import FLORA,BIRDS
import sys
sys.path.insert(0,str(ROOT/'scenes'))
import birdnet
import perch
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.signal import resample_poly
from itertools import islice
import time

CACHE=SUBSET.parent/'frozen'
INPUTS=[Path(__file__),ROOT/'bridge/perch.py',ROOT/'scenes/birdnet.py',A/'collect.py',A/'registry.py',FLORA,BIRDS]
SIG=H(''.join(hashfile(p) for p in INPUTS))


def signal_id(row):
    return str(row['rate'])+'_'+row['audio']


def checked(folder):
    rec=jread(folder/'view.json')
    from zero.collect_release import digest
    assert digest(folder/'waveforms.npz')==rec['waveforms']
    return rec


def unique(j,seen):
    folder=SUBSET/str(j)
    record=checked(folder)
    need={}
    for row in record['rows']:
        key=signal_id(row)
        if key in seen:continue
        seen.add(key)
        need[key]=row['key']
    return folder,need,record['waveforms']


def signals(folder,need):
    with np.load(folder/'waveforms.npz',allow_pickle=False) as f:
        for sig,key in need.items():
            x=f[key]
            rate,checksum=sig.split('_')
            assert len(x)>0 and len(x)<=10*int(rate) and H(x.tobytes())==checksum
            yield x,int(rate)


def blocks(items,k):
    iterator=iter(items)
    while batch:=list(islice(iterator,k)):
        yield batch


def normalize(x):
    x=x-x.mean(-1,keepdims=True)
    return np.asarray(x*(.25/np.maximum(1.e-8,abs(x).max(-1,keepdims=True))),dtype='f')


def bird_windows(x,width,step):
    last=max(0,len(x)-width)
    starts=list(range(0,last+1,step))
    if last>starts[-1] and last-starts[-1]>step//5:
        starts.append(last)
    elif len(starts)>1:
        starts[-1]=last
    y=np.stack([np.resize(x[s:s+width],144000) for s in starts]).astype('f')
    return y


def features(pair):
    x,sr=pair
    a=resample_poly(x,32000,sr)
    b=resample_poly(x,48000,sr)
    starts=perch.positions(len(a),80000)
    padded=np.stack([np.pad(a[i:i+160000],(0,max(0,160000+i-len(a)))) for i in starts])
    # A separate repeated view tests whether zero padding attenuates short calls.
    if len(a)<160000:
        padded=np.concatenate((padded,np.resize(a,(1,160000))),axis=0)
    p=normalize(padded)
    m=bird_windows(b,144000,48000)
    # Use nonoverlapping one-second crops for the local pass.
    local=bird_windows(b,48000,48000)
    assert np.isfinite(p).all() and np.isfinite(m).all() and np.isfinite(local).all()
    return p,m,local,len(a)<160000


def predict(group,pc,bn):
    p,m,b,short=zip(*group)
    sequence=np.concatenate(p)
    pl,emb=pc.run(['label','embedding'],{'inputs':sequence})
    assert pl.shape==(len(sequence),14795) and emb.shape==(len(sequence),1536)
    mix=np.concatenate(m+b)
    result=np.concatenate([birdnet.predict(bn,mix[i:i+20]) for i in range(0,len(mix),20)])
    assert result.shape==(len(mix),6522)
    pos=main=0
    local=sum(map(len,m))
    for x,y,z,d in zip(p,m,b,short):
        sel=slice(pos,pos+len(x)-int(d))
        u=pl[sel]
        v=result[main:main+len(y)]
        w=result[local:local+len(z)]
        assert len(u)>=1 and len(v)>=1 and len(w)>=1
        row=dict(p_mean=u.mean(0),p_max=u.max(0),p_extra=pl[pos+len(x)-1] if d else u.max(0),
               b_max=v.max(0),b_mean=v.mean(0),b_local=w.max(0),latent=emb[sel].mean(0))
        yield row
        pos+=len(x)
        main+=len(y)
        local+=len(z)
    assert pos==len(sequence) and local==len(result) and main==sum(map(len,m))


def save_part(path,keys,outputs,source):
    assert len(keys)==len(outputs)>0
    arrays={k:np.asarray([r[k] for r in outputs],dtype='f2') for k in outputs[0]}
    for a in arrays.values():assert np.isfinite(a).all()
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez(f,sig=SIG,source=source,keys=keys,**arrays)
    tmp.replace(path)
    save(path.with_suffix('.json'),dict(hash=hashfile(path),sig=SIG,keys=keys,source=source),True)


def valid(path,keys,source):
    index=path.with_suffix('.json')
    if not path.exists() or not index.exists():
        return False
    payload=jread(index)
    assert payload==dict(hash=hashfile(path),sig=SIG,keys=keys,source=source),path
    return True


def encode(limit=0):
    t0=time.monotonic()
    CACHE.mkdir(parents=True,exist_ok=True)
    available=sorted([int(p.parent.name) for p in SUBSET.glob('*/view.json')],reverse=True)
    assert available==list(range(30,min(available)-1,-1))
    seen=set()
    pc=perch.session()
    bn=birdnet.session()
    assert pc.get_providers()[0]==bn.get_providers()[0]=='CUDAExecutionProvider'
    pending=0
    with ThreadPoolExecutor(max_workers=3) as pool:
        for j in available:
            folder,need,source=unique(j,seen)
            path=CACHE/f'part-{j:02d}.npz'
            if not limit and valid(path,list(need),source):
                continue
            if limit:
                need=dict(list(need.items())[:limit])
            out=[]
            for group in blocks(signals(folder,need),54):
                for batch in blocks(pool.map(features,group),3):
                    out.extend(predict(batch,pc,bn))
                if len(out)%270==0:
                    print(j,len(out),'of',len(need),round(time.monotonic()-t0,2),'s',flush=True)
            if limit:
                print(len(out),{k:(v.shape,round(float(v.max()),3)) for k,v in out[-1].items()})
                print('repeated input max differences')
                first=features(next(signals(folder,need)))
                repeated=next(predict([first],pc,bn))
                for key in out[0]:
                    delta=abs(out[0][key]-repeated[key]).max()
                    print(key,delta)
                    assert delta<.01
                break
            save_part(path,list(need),out,source)
            pending+=len(need)
            print('completed',j,len(out),'cumulative',pending,'elapsed',round(time.monotonic()-t0,1),flush=True)
    if not limit:print('distinct waveforms',len(seen),'remaining shards',min(available))


if __name__=='__main__':
    encode(27 if 'test' in sys.argv else 0)
