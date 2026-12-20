"""Fixed decoding of what can be recovered from the displayed text alone."""
from hashlib import sha256
from pathlib import Path
from itertools import combinations
import json
import numpy as np

ROOT=Path(__file__).resolve().parent
ORDERS=['AABB','ABAB','ABBA']
METHODS=['letters','shuffled','aligned','pooled']
EDGES=list(combinations(range(4),2))
VERSIONS=['replay','background','same_source']


def prepare(word,i):
    def key(j):
        return sha256(f'motif-shuffle/{i}/{j}'.encode()).hexdigest()
    return ''.join(word[j] for j in sorted(range(32),key=key))


def decode(view,key,i,truth):
    if key in ('letters','shuffled'):
        word=view['letters']
        if key=='shuffled':
            word=prepare(word,i)
        parts=[word[j:j+8] for j in range(0,32,8)]
        edges=[sum(x==y for x,y in zip(parts[a],parts[b])) for a,b in EDGES]
    else:
        edges=view[key]
    totals=[edges[j]+edges[5-j] for j in range(3)]
    winners=[s for s,n in zip(ORDERS,totals) if n==max(totals)]
    return dict(totals=totals,winners=winners,credit=int(truth in winners)/len(winners))


def bootstrap(samples,indices):
    draws=samples[indices].mean(axis=1)
    return dict(estimate=float(np.mean(samples)),ci=np.quantile(draws,[.025,.975]).tolist())


def main():
    rows=json.loads((ROOT/'motif_displays.json').read_text())
    groups=np.array([[r['case_index'] for r in rows if r['alphabet']==j] for j in range(18)])
    assert groups.shape==(18,4) and sorted(groups.ravel())==list(range(72))
    rng=np.random.default_rng(83220)
    picks=np.column_stack([rng.integers(a,a+9,size=(20000,9)) for a in [0,9]])
    indices=groups[picks].reshape(20000,72)
    result={}
    allpred={}
    for v in VERSIONS:
        data={}
        stats={}
        allpred[v]={}
        for enc in ['song','mel']:
            for k in METHODS:
                name=enc+'_'+k
                pred=[decode(q['views'][v][enc],k,i,q['order']) for i,q in enumerate(rows)]
                allpred[v][name]=pred
                data[name]=np.array([r['credit'] for r in pred])
                stats[name]=dict(**bootstrap(data[name],indices),credit=float(data[name].sum()),
                                 ties=sum(len(r['winners'])>1 for r in pred),
                                 full=sum(r['credit']==1 for r in pred))
        contrasts=[(k+'_'+a,k+'_'+b) for k in ['song','mel'] for a,b in
                   [('aligned','letters'),('pooled','aligned'),('letters','shuffled')]]
        contrasts.extend([('song_'+k,'mel_'+k) for k in METHODS])
        delta={a+'_vs_'+b:bootstrap(data[a]-data[b],indices) for a,b in contrasts}
        result[v]=dict(scores=stats,contrasts=delta)
        print(v)
        for enc in ('song','mel'):
            print(enc,' '.join('%s %.1f%% (%d ties)'%(k,stats[enc+'_'+k]['estimate']*100,stats[enc+'_'+k]['ties']) for k in METHODS))
        for k,s in delta.items():
            if k.startswith('song_') and 'shuffled' not in k:
                print(k,('%.1f [%.1f, %.1f]'%tuple(100*x for x in [s['estimate'],*s['ci']])))
    (ROOT/'motif_scores.json').write_text(json.dumps(dict(results=result,predictions=allpred),allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
