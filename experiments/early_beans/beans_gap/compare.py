"""No fitted components. Write predictions before opening the gold files for scoring."""
from pathlib import Path
import csv,json
import numpy as np
from scipy.stats import rankdata

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'beans_presence'
TASKS=['bird-presence','amphibian-presence']
def original(code):
    out=[]
    for n,line in enumerate((BASE/'responses'/f'{code}.txt').read_text().splitlines(),1):
        label,left,right=line.split()
        assert int(label)==n and len(left+right)==10
        out.extend(int(x) for x in left+right)
    assert len(out)==400
    return np.array(out)

def blind():
    a=np.load(ROOT/'blind_clap.npz')
    ids=a['ids']; T=a['tasks']; panels=a['panels']
    assert len(ids)==len(set(ids))==800
    y={k:dict(zip(ids[:400],original(c),strict=True)) for k,c in [('neural','m47'),('direct','c29'),('mel','h54'),('combined','w83')]}
    tindex=np.array([TASKS.index(t) for t in T])
    p=a['scores']
    margins=np.array([v[t]-max(np.delete(v,t)) for v,t in zip(p,tindex)])
    margins[a['sil']]=-1.
    assert np.isfinite(margins).all()
    fixed=(margins>0).astype(int)
    output=[]
    for t in TASKS:
        z=np.load(BASE/'transfer'/f'{t}.npz')
        ref=np.array([np.where(ids==r)[0].item() for r in z['ref_ids']])
        query=np.where((T==t)&(panels=='transfer'))[0]
        assert np.array_equal(ids[query],z['ids'])
        assert not set(ids[ref])&set(ids[query])
        orig=np.array([y['neural'][i] for i in ids[ref]])
        agree=orig==np.array([y['direct'][i] for i in ids[ref]])
        sim=z['similarity']
        assert np.array_equal(z['votes'],orig)
        top=sim.argsort(1)[:,-7:]
        filtered=np.where(agree[None,:],sim,-np.inf).argsort(1)[:,-7:]
        alt=(a['embeddings'][query]@a['embeddings'][ref].T).argsort(1)[:,-7:]
        for panel in ('pilot','transfer'):
            idx=np.where((T==t)&(panels==panel))[0]
            median=np.median(margins[idx])
            for i,j in enumerate(idx):
                k=ids[j]
                r=dict(id=str(k),panel=panel,task=t,clap=int(fixed[j]),score=float(margins[j]),
                       median_split=int(margins[j]>median),best=str(a['categories'][p[j].argmax()]))
                if panel=='pilot':
                    r.update({a:int(b[k]) for a,b in y.items()})
                    r['vote']=int(sum(r[c] for c in ['neural','direct','mel'])>=2)
                    r['vote_clap']=int(sum(r[c] for c in ['neural','direct','clap'])>=2)
                else:
                    r['first_neighbor']=str(ids[ref[top[i,-1]]])
                    r['knn_astra']=int(orig[top[i]].sum()>=4)
                    r['knn_agreement']=int(orig[filtered[i]].sum()>=4)
                    r['knn_clap']=int(fixed[ref][top[i]].sum()>=4)
                    r['knn_clap_space']=int(fixed[ref][alt[i]].sum()>=4)
                output.append(r)
    (ROOT/'predictions.json').write_text(json.dumps(output,indent=1)+'\n')

def evaluate():
    rows=json.loads((ROOT/'predictions.json').read_text())
    gold={r['id']:int(r['gold']) for d in [BASE,BASE/'transfer'] for r in csv.DictReader((d/'predictions.csv').open())}
    assert len(gold)==len(rows)==800
    out={}
    for panel in ['pilot','transfer']:
        out[panel]={}
        for t in TASKS:
            sub=[r for r in rows if r['panel']==panel and r['task']==t]
            y=np.array([gold[r['id']] for r in sub])
            assert len(y)==200 and sum(y)==100
            if panel=='pilot':
                for r in sub:
                    for name,keys in [('either',['neural','direct']),('any_astra',['neural','direct','mel','combined'])]:
                        r[name]=gold[r['id']] if any(r[k]==gold[r['id']] for k in keys) else 1-gold[r['id']]
            else:
                for r in sub:r['neighbor_concordance']=gold[r['first_neighbor']]
            scores={}
            for k in sub[0]:
                if k in ('id','task','panel','score','best','first_neighbor'):continue
                p=np.array([r[k] for r in sub])
                scores[k]=dict(correct=int(sum(p==y)),tp=int(sum(p*y)),tn=int(sum((1-p)*(1-y))))
            scores['clap']['auc']=float((rankdata([r['score'] for r in sub])[y==1].sum()-5050)/10000)
            if panel=='pilot':
                shared=[r for r in sub if r['direct']!=gold[r['id']] and r['neural']!=gold[r['id']]]
                scores['clap']['recoveries']=sum(r['clap']==gold[r['id']] for r in shared)
            print(panel,t,scores['clap'],{k:v['correct'] for k,v in scores.items()})
            out[panel][t]=scores
    (ROOT/'scores.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':
    blind();evaluate()
