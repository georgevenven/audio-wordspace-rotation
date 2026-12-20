"""Score within-recording repetitions using only the compact displays."""
from pathlib import Path
import sys
import json
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from motif_score import METHODS,decode,bootstrap

KEYS=METHODS+['dynamic']


def main():
    rows=json.loads((ROOT/'local_repeat_displays.json').read_text())
    groups=np.array([[r['case_index'] for r in rows if r['alphabet']==j] for j in range(18)])
    assert groups.shape==(18,4) and sorted(groups.ravel())==list(range(72))
    rng=np.random.default_rng(83220)
    draws=np.column_stack([rng.integers(a,a+9,size=(20000,9)) for a in [0,9]])
    indices=groups[draws].reshape(20000,72)
    result={}
    allpred={}
    for v in ['clean','equal','louder']:
        stats={}
        data={}
        allpred[v]={}
        for enc in ['song','mel']:
            for k in KEYS:
                name=enc+'_'+k
                pred=[decode(q['views'][v][enc],k,i,q['order']) for i,q in enumerate(rows)]
                allpred[v][name]=pred
                data[name]=np.array([r['credit'] for r in pred])
                stats[name]=dict(**bootstrap(data[name],indices),credit=float(data[name].sum()),
                                 ties=sum(len(r['winners'])>1 for r in pred),
                                 full=sum(r['credit']==1 for r in pred))
        contrasts=[(k+'_'+a,k+'_'+b) for k in ['song','mel'] for a,b in
                   [('aligned','letters'),('pooled','aligned'),('letters','shuffled'),('dynamic','aligned')]]
        contrasts.extend([('song_'+k,'mel_'+k) for k in KEYS])
        delta={a+'_vs_'+b:bootstrap(data[a]-data[b],indices) for a,b in contrasts}
        result[v]=dict(scores=stats,contrasts=delta)
        print(v)
        for enc in ('song','mel'):
            print(enc,' '.join('%s %.1f%% (%d ties)'%(k,stats[enc+'_'+k]['estimate']*100,stats[enc+'_'+k]['ties']) for k in KEYS))
        for k,s in delta.items():
            if 'shuffled' not in k:
                print(k,('%.1f [%.1f, %.1f]'%tuple(100*x for x in [s['estimate'],*s['ci']])))
    (ROOT/'local_repeat_scores.json').write_text(json.dumps(dict(results=result,predictions=allpred),allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
