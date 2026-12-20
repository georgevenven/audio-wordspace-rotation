"""Optionally reconstruct every alphabet and continuous match from local frame distances."""
from pathlib import Path
from hashlib import sha256
import sys
import json
import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import pdist, squareform

ROOT=Path(__file__).resolve().parent
COUNTS=[12,8,6,4]


def read(name):
    return json.loads((ROOT/(name+'.json')).read_text())


def generate(cases):
    fields={}
    for case in cases:
        i=case['id']
        with np.load(ROOT/'cache'/('z'+i+'.npz'),allow_pickle=False) as raw:
            for enc in ('song','mel'):
                x=np.concatenate([raw[enc+str(k)] for k in range(6)]).astype(float)
                x-=x.mean(0)
                fields[enc+i]=pdist(x,metric='cosine')
    np.savez_compressed(ROOT/'frame_distances.npz',**fields)


def main():
    cases=read('cases')
    if '--from-features' in sys.argv:
        generate(cases)
    codes={k:read('codes'+str(k)) for k in COUNTS}
    continuous=read('continuous')
    count=0
    errors=[]
    with np.load(ROOT/'frame_distances.npz',allow_pickle=False) as d:
        assert len(d)==len(cases)*2==192
        for i,c in enumerate(cases):
            key=c['key']
            alphabet=sorted('abcefgijkpqr',key=lambda s:sha256(('dax-mip-1/symbols/'+key+'/'+s).encode()).hexdigest())
            lengths=[8,8]+[12 if q==c['stretch'] else 8 for q in range(4)]
            parts=np.split(np.arange(sum(lengths)),np.cumsum(lengths)[:-1])
            for enc in ('song','mel'):
                v=d[enc+c['id']]
                m=squareform(v)
                assert np.isfinite(m).all() and m.shape==(sum(lengths),)*2
                labels=cut_tree(linkage(v,method='average'),n_clusters=COUNTS)
                for n,ids in zip(COUNTS,labels.T):
                    words=[''.join(alphabet[a] for a in ids[part]) for part in parts]
                    assert words==codes[n][i][enc]
                    count+=1
                for j,b in enumerate(parts[2:]):
                    for h,a in enumerate(parts[:2]):
                        u=m[np.ix_(a,b)]
                        sim=1-(u.min(0).mean()+u.min(1).mean())/2
                        errors.append(abs(sim-continuous[i][enc][j][h]))
    assert count==768 and len(errors)==1536 and max(errors)<1.e-6
    print('Reproduced',count,'alphabets and',len(errors),'continuous match scores. Max absolute error',float(max(errors)))


if __name__=='__main__':
    main()
