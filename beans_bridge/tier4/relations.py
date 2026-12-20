"""Independent, untrained in-context matching. A clip is read once per episode from unlabeled features."""
from common import *
import numpy as np,sys,functools,time
from scipy.special import softmax
import itertools
DETECT={'gibbon':3,'dcase':4}
NAMES=['SongMAE','AVES','BirdAVES','Perch']
def norm(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-8)
def course(n):return (np.arange(n)+.5)/n
def attention(level):
    # Only the levels recovered by SongMAE's own decoder enter this route.
    low,peak=np.percentile(level,[18,99.5])
    x=np.clip((level-low)/max(peak-low,3.),0,1)
    w=.02+.98*x**2.5
    return w/w.sum()
def view(v,level):
    y=v.astype('f')
    # Common foreground weights, evaluated at this encoder's own time grid.
    l=np.interp(course(len(y)),course(len(level)),level)
    w=attention(l).astype('f')
    # Include trained timbre, texture and local sequence geometry in separate summaries.
    u=norm(y)
    g=norm(y.mean(0));h=norm(w@y)
    texture=norm(np.sqrt(np.maximum(0,w@np.square(y-w@y))))
    # Keep high-energy frames and very short clips. Thin long sequences by pooling.
    ok=(l>=max(l.max()-18,.5*(np.percentile(l,20)+l.max())))
    if not ok.any():ok[l.argmax()]=True
    if ok.sum()>100:
        sel=np.flatnonzero(ok)
        sub=np.interp(course(100),np.cumsum(w[sel])/w[sel].sum(),sel)
        ok[:]=False;ok[np.rint(sub).astype(int)]=True
    f=u[ok];wf=w[ok];wf/=wf.sum()
    return np.array((g,h,texture)),f,wf
def makeclip(path):
    key=Path(path).stem+'.npz';cache=ROOT/'cache'
    with np.load(cache/'t4song'/key) as d:
        s=d['z'].astype('f');level=d['level']
    parts=[[view(s,level)]]
    for enc in ['aves-base-all','birdaves-biox-large']:
        with np.load(cache/enc/key) as d:parts.append([view(layer,level) for layer in d['z']])
    with np.load(cache/'t4'/key) as d:
        assert 'l' not in d
        n=int(d['samples']);z=d['z'].astype('f');starts=d['offsets']
        valid=np.clip(np.arange(16)*10000+5000,1,160000)[None]+starts[:,None]
        idx=np.argsort(valid.ravel());idx=idx[valid.ravel()[idx]<=max(n,5000)]
        p=z.mean(axis=2).reshape(-1,1536)[idx]
        v=view(p,level)
        # Perch's original global embedding is also meaningful for very short padded clips.
        v[0][0]=norm(d['e'].mean(axis=0))
        parts.append([v])
    return parts
def match(a,b):
    ga,x,wx=a;gb,y,wy=b
    sim=x@y.T
    u=sim.max(axis=1);v=sim.max(axis=0)
    avg=.5*(wx@u+wy@v)
    whole,focus,spread=np.sum(ga*gb,axis=1)
    # Resample by cumulative active mass so silence occupies little of the trace.
    def at(values,w):
        c=np.cumsum(w)-w/2
        return np.interp(course(4),c,values)
    # Four clip summaries and four positions, chronological in the first input.
    return np.r_[whole,focus,.74*focus+.26*spread,avg,.35*avg+.65*at(u,wx)],np.r_[whole,focus,.74*focus+.26*spread,avg,.35*avg+.65*at(v,wy)]
def pair(a,b):
    result=[]
    for aa,bb in zip(a,b):
        result.append(np.mean([match(x,y) for x,y in zip(aa,bb,strict=True)],axis=0))
    return np.asarray(result).transpose(1,0,2)
def encode(name,paths,clips):
    n=DETECT.get(name,4);nr=len(paths)-1
    has_bg=nr>n;detect=name in DETECT
    assert nr in ([n,n+1] if detect else [n])
    # Compute each reference's similarity to the *other* references as a specificity control.
    q=clips[paths[-1]];refs=[clips[x] for x in paths[:-1]]
    sim=np.stack([pair(q,r)[0] for r in refs],axis=-1)
    between=np.zeros((4,8,nr,nr))
    for i,j in itertools.combinations(range(nr),2):
        ij,ji=pair(refs[i],refs[j])
        between[:,:,i,j]=ij;between[:,:,j,i]=ji
    nonself=~np.eye(nr,dtype=bool)
    rs=between[:,:,nonself].reshape(4,8,nr,nr-1)
    # Reference-specific temperature and a small penalty for matching many unrelated sounds.
    d=np.maximum(.0005,1-sim)
    others=np.maximum(.0005,1-rs)
    hub=np.log(others).mean(-1)
    logit=-np.log(d)+.33*(hub-hub.mean(-1,keepdims=True))
    ref_spread=np.std(np.log(others).reshape(4,8,-1),axis=2,keepdims=True)
    temp=np.maximum(.035,.70*ref_spread+.28*logit.std(-1,keepdims=True))
    if detect:
        # Under the null the closest hit is comparable to a close support-support pair.
        # Use an actual background as additional evidence for the null when one is provided.
        limit=-np.log(np.quantile(others.reshape(4,8,-1),.23,axis=-1))
        if has_bg:limit=np.maximum(limit,logit[:,:,n])
        logit=np.concatenate([logit[:,:,:n],limit[:,:,None]],axis=2)
    logits=(logit-logit.max(-1,keepdims=True))/temp
    prob=softmax(logits,axis=2)
    assert np.isfinite(prob).all()
    return dict(weights=np.round(prob,7).tolist(),similarity=np.round(sim,6).tolist(),other=np.round(rs,6).tolist())
def main():
    for name,t in T4.items():
        start=time.time();rows=jread(D/(t+'.json'));assert len(rows)==200
        dest=T/(name+'_relations.json')
        if dest.exists():
            assert list(jread(dest))==[r['id'] for r in rows]
            print(name,'existing',flush=True);continue
        clips={p:makeclip(p) for p in sorted({p for x in rows for p in x['paths']})}
        out={}
        for r in rows:out[r['id']]=encode(name,r['paths'],clips)
        save(dest,out,True);del clips
        print(name,len(out),'in',round(time.time()-start,2),'s',flush=True)
if __name__=='__main__':main()
