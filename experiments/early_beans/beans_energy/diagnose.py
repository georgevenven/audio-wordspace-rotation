"""Exploratory checks of response consistency and description similarity in local neighborhoods."""
from collections import Counter
import csv
from itertools import combinations
import json
import re
from pathlib import Path
import sys
import numpy as np
from math import sqrt

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from align_extra import MAPS,centered,trigrams,PAIRS
from analyze import csvrows,quant
from decode import check
from prompts import read
from relabel import REORDERS


def assignment_check(rows, rel):
    orders=read('relabel.json')['new_to_old_zero_based']
    text=centered([list(map(int,r['language_scores'])) for r in rows])
    edge_map=np.array([[PAIRS.index(tuple(sorted(['ABCD'.index(w[i]),'ABCD'.index(w[j])]))) for i,j in PAIRS] for w in MAPS])
    result={}
    for enc in ['song','mel']:
        x=centered([np.round(1000*np.array(t[enc]['cosine'])) for t in rel])
        scores=np.einsum('ijk,ik->ij',text[:,edge_map],x)
        methods=['gold',enc+'_links','direct',enc+'_letters']
        if enc=='song':
            methods+=['song_relabel','mixed_time']
        table={}
        for k in methods:
            ids=[MAPS.index(r[k]) for r in rows]
            values=scores[np.arange(len(rows)),ids]
            table[k]=dict(mean=float(values.mean()),by_case=values.tolist())
        result[enc]=table
    follow={}
    for stat in ['items','closest','all_four']:
        pmf=np.array([1.])
        observed=0
        right=0
        for row,case,p in zip(rows,rel,orders):
            x=row['song_links'];y=row['same_screen']
            pair=PAIRS[np.argmax(case['song']['cosine'])]
            def agreement(q):
                new=''.join(y[q.index(k)] for k in range(4))
                if stat=='items':
                    return sum(a==b for a,b in zip(x,new))
                if stat=='closest':
                    return int({new[i] for i in pair}=={x[i] for i in pair})
                return int(new==x)
            score=agreement(p)
            observed+=score
            if stat=='items':
                right+=sum(a==b==c for a,b,c in zip(x,row['song_relabel'],row['gold']))
            elif stat=='closest':
                right+=int(score and {x[i] for i in pair}=={row['gold'][i] for i in pair})
            else:
                right+=int(score and x==row['gold'])
            pmf=np.convolve(pmf,np.bincount([agreement(q) for q in REORDERS])/len(REORDERS))
        assert abs(pmf.sum()-1)<1.e-10
        follow[stat]=dict(observed=observed,expected=float(pmf@np.arange(len(pmf))),right=right,
                          exact_p=float(pmf[observed:].sum()),null_interval=[int(np.searchsorted(pmf.cumsum(),v)) for v in [.025,.975]])
    return dict(correlations=result,agreement=follow)


def neighborhood(rows,rel):
    sources=np.repeat([r['source'] for r in rows],4)
    texts=[d[ord(k)-65] for d,r in zip(read('descriptions.json'),rows) for k in r['gold']]
    cleaned=[' '.join(re.findall(r'[a-z0-9]+',t.lower())) for t in texts]
    words=[trigrams(t) for t in texts]
    norms=[sqrt(sum(v*v for v in row.values())) for row in words]
    y=np.array([[sum(c*v.get(k,0) for k,c in u.items())/max(1.e-14,norms[i]*norms[j]) for j,v in enumerate(words)] for i,u in enumerate(words)])
    assert np.allclose(y,y.T)
    keep=(sources[:,None]==sources[None,:])&~np.eye(len(texts),dtype=bool)
    assert (keep.sum(1)==143).all()
    diff=np.not_equal.outer(cleaned,cleaned)
    groups={src:np.where(sources==src)[0] for src in sorted(set(sources))}
    allgroups=dict(groups,all=np.arange(len(sources)))
    def record(x):
        return {k:float(x[idx].mean()) for k,idx in allgroups.items()}
    result=dict(random=record((y*keep).sum(1)/keep.sum(1)),
                random_distinct=record((y*keep*diff).sum(1)/(keep*diff).sum(1)),methods={})
    rng=np.random.default_rng(789324)
    # Reassign whole captions once per permutation. The neighbors are fixed.
    shuffle=np.empty((20000,len(sources)),dtype=np.int32)
    for ids in groups.values():
        shuffle[:,ids]=rng.permuted(np.broadcast_to(ids,(20000,len(ids))),axis=1)
    with np.load(ROOT/'neighborhood.npz') as z:
        for k in ['song','mel']:
            x=z[k]
            assert x.shape==(288,288) and np.allclose(x,x.T)
            for i,r in enumerate(rel):
                assert np.allclose([x[4*i+a,4*i+b] for a,b in PAIRS],r[k]['cosine'],atol=1e-5)
            other=np.where(keep,x,-np.inf)
            order=np.argsort(-other,axis=1,kind='stable')[:,:5]
            unique=np.argsort(-np.where(keep&diff,x,-np.inf),axis=1,kind='stable')[:,:5]
            assert np.all(keep[np.arange(len(keep))[:,None],order])
            matrix={}
            for count in (1,5):
                nb=order[:,:count]
                loc=y[np.arange(len(keep))[:,None],nb]
                unc=y[np.arange(len(keep))[:,None],unique[:,:count]]
                null=[]
                for part in np.array_split(shuffle,100):
                    v=y[part[:,:,None],part[:,nb]]
                    null.extend(v.mean(axis=(1,2)).tolist())
                null=np.asarray(null)
                assert abs(null.mean()-result['random']['all'])<.0005
                p=(1+int((null>=loc.mean()-1.e-12).sum()))/(len(null)+1)
                matrix[str(count)]=dict(score=record(loc),null95=quant(null),p=p,distinct=record(unc),
                    identical=int((~diff[np.arange(len(keep))[:,None],nb]).sum()),
                    in_same_quartet=int((nb//4==np.arange(len(nb))[:,None]//4).sum()))
            result['methods'][k]=matrix
    return result


def main():
    for name in ['joined','results','neighborhood_plan','locked']:
        check(name+'.sha256')
    rows=[dict(**r,**extra) for r,extra in zip(csvrows('language.csv'),csvrows('followup.csv'),strict=True)]
    rel=read('relations.json')
    checks=assignment_check(rows,rel)
    print('Agreement under renumbering',checks['agreement'])
    for k,s in checks['correlations'].items():
        print(k,{m:round(r['mean'],4) for m,r in s.items()})
    checks['neighbors']=neighborhood(rows,rel)
    print('Random within source',checks['neighbors']['random'])
    for k,s in checks['neighbors']['methods'].items():
        for count,v in s.items():
            print(k,count,v)
    (ROOT/'diagnostic_results.json').write_text(json.dumps(checks,indent=1,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
