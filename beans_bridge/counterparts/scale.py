"""Episode-local distance ruler. Compute reference endpoints without seeing test answers."""
from common import *
import numpy as np
from functools import lru_cache
from itertools import combinations
HOME=ROOT/'counterparts'
DEST=ROOT/'cache/counterparts'
MODELS=('EAT','AVES')
NAMES={**T4,'zebra':'zebra-4way'}
DETECTION={'gibbon':3,'dcase':4}
def unit(x):
    return x/np.maximum(1.e-7,np.linalg.norm(x,axis=-1,keepdims=True))

def load(path):
    x=np.load(path).astype('f')
    # Stack the raw and focused versions, and their three transformed copies.
    v=x[[0,1,2,3,4,5,6,7,8]]
    return unit(v.mean(2)),unit(v.std(2)),unit(v)

def distance(x,y,a,b):
    """Log cosine distance, global location, variation, and two-way nearest temporal neighbor."""
    log=lambda d:np.log(np.maximum(d,.0005))
    h,l,u=x;g,k,v=y
    mean=log(1-(h[a]*g[b]).sum(-1))
    spread=log(1-(l[a]*k[b]).sum(-1))
    sim=u[a]@v[b].transpose(0,1,3,2)
    shape=log(1-.5*(sim.max(-1).mean(-1)+sim.max(-2).mean(-1)))
    return np.stack([mean,spread,shape],axis=-1)
def changes(x):
    # (view, augmentation, encoder layer, measurement component)
    return distance(x,x,[0,0,0,1,1,1],[3,4,5,6,7,8]).reshape(2,3,2,3)
def contrast(x,y):
    return distance(x,y,[0,1,2],[0,1,2])
def average(arr):
    return (arr@np.array([.43,.14,.43])).mean(axis=-1)
def evaluate(reference,changes_per_ref,pair):
    r=len(reference)-1
    same=np.array([changes_per_ref[h] for h in reference[:r]])
    dissimilar=np.stack([np.stack([pair(u,v) for j,v in enumerate(reference[:r]) if i!=j]) for i,u in enumerate(reference[:r])])
    test=np.stack([pair(u,reference[-1]) for u in reference[:r]])
    negative=.6*np.median(dissimilar,axis=1)+.4*np.median(dissimilar,axis=(0,1))
    positive=np.median(same,axis=2)
    spread=dissimilar.std((0,1))
    # Small positive–negative separations are unreliable. Bound the gain for each component.
    size=np.maximum(np.maximum(.1,spread[:2]),negative[:,:2]-positive)
    evidence=(negative[:,:2]-test[:,:2])/size
    change=average(np.clip(evidence,-1.5,2.5))
    rank=average(np.clip((negative-test)/np.maximum(.08,spread),-4,4))
    # Endpoints and readings before subtraction are measured in the same log metric.
    axes=np.stack([average(positive),average(negative[:,:2]),average(test[:,:2])],axis=-1)
    return change,rank,axes
def run_model(model):
    check(HOME/(model+'.sha256'));check(HOME/'inputs.sha256')
    directory=DEST/hashfile(HOME/'inputs.sha256')[:16]/model
    manifest=jread(HOME/(model+'.json'))
    @lru_cache(maxsize=256)
    def features(k):
        p=directory/(k+'.npy')
        assert hashfile(p)==manifest[k]
        return load(p)
    @lru_cache(maxsize=16384)
    def cached(a,b):return contrast(features(a),features(b))
    def pair(a,b):return cached(min(a,b),max(a,b))
    controls={};out={}
    for name,task in NAMES.items():
        data={}
        for r in jread(D/(task+'.json')):
            ids=[Path(v).stem for v in r['paths']]
            for k in ids[:-1]:
                if k not in controls:controls[k]=changes(features(k))
            value,rank,axes=evaluate(ids,controls,pair)
            assert np.isfinite(axes).all()
            data[r['id']]=dict(change=value.round(6).tolist(),rank=rank.round(6).tolist(),axes=axes.round(6).tolist())
        print(model,name,len(data),'cases',cached.cache_info(),flush=True)
        out[name]=data
    return out
def main():
    v={m:run_model(m) for m in MODELS}
    dest=HOME/'evidence.json'
    if dest.exists():assert jread(dest)==v
    else:save(dest,v,True)
    freeze(HOME/'evidence.sha256',[Path(__file__),dest,HOME/'inputs.sha256',*[HOME/(m+'.sha256') for m in MODELS]])
if __name__=='__main__':main()
