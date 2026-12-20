"""Fixed unsupervised smoothing test using only saved guesses, audio and vectors."""
from pathlib import Path
import csv,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parent
GAP=ROOT.parent
PRES=GAP.parent/'beans_presence'
FULL=GAP/'full'
sys.path.insert(0,str(GAP))
from compare import original,TASKS
def read(p):return json.loads(p.read_text())
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-9)
def main():
    pilot=read(PRES/'manifest.json')
    second=read(PRES/'transfer/manifest.json')
    refs=np.load(PRES/'vectors.npz')
    hold=np.load(PRES/'transfer/vectors.npz')
    new=np.load(ROOT/'vectors.npz')
    assert list(refs['ids'])==[r['id'] for r in pilot]
    assert list(hold['ids'])==[r['id'] for r in second]
    files=[r['path'] for r in pilot+second]+list(new['paths'])
    assert len(files)==len(set(files))==3141
    where={k:i for i,k in enumerate(files)}
    silence=np.hstack([z['silent'] for z in (refs,hold,new)])
    features={k:np.concatenate([z[k] for z in (refs,hold,new)]) for k in ['neural','mel']}
    perch=np.load(FULL/'embeddings.npz')
    loc={k:i for i,k in enumerate(perch['paths'])}
    features['perch']=perch['vectors'][[loc[p] for p in files]]
    assert (np.abs(np.linalg.norm(features['perch'],axis=1)-1)<1e-6).all()
    q_all=read(FULL/'manifest.json')
    clap={r['id']:r['clap'] for r in read(GAP/'predictions.json') if r['panel']=='pilot'}
    bank_votes={'astra':original('m47'),'swapped':original('r16'),'combined':original('w83'),
          'pitch':np.array([int((f>=2000)==(r['task']=='bird-presence')) for r,f in zip(pilot,refs['direct'][:,1])]),
          'clap':np.array([clap[r['id']] for r in pilot])}
    out=[]
    for t in TASKS:
        bank=np.array([i for i,r in enumerate(pilot) if r['task']==t and not silence[i]])
        all_task_refs={r['path'] for r in pilot if r['task']==t}
        records=[r for r in q_all if r['task']==t and r['path'] not in all_task_refs]
        paths=sorted({r['path'] for r in records})
        q=np.array([where[x] for x in paths])
        assert not (set(q)&set(bank))
        lookup={p:j for j,p in enumerate(paths)}
        # No duplicated signal can contribute additional evidence in the graph.
        print(t,'bank',len(bank),'query files',len(q),'questions',len(records))
        guess=np.stack([v[bank] for v in bank_votes.values()],axis=1)
        W=guess/guess.sum(axis=0)-(1-guess)/(1-guess).sum(axis=0)
        assert np.max(np.abs(W.sum(axis=0)))<1e-10
        values={}
        for enc,F in features.items():
            if enc=='perch':
                ref=F[bank];query=F[q]
            else:
                center=F[bank].mean(0,dtype=np.float64)
                weight=np.sqrt([.50,.24,.13,.13])[None,:,None]
                ref=(unit(F[bank]-center)*weight).reshape(len(bank),-1)
                query=(unit(F[q]-center)*weight).reshape(len(q),-1)
            direct=(query@ref.T)@W
            sim=query@query.T
            np.fill_diagonal(sim,-np.inf)
            sim[:,silence[q]]=-np.inf
            neighbors=np.argpartition(-sim,31,axis=1)[:,:32]
            assert not np.any(neighbors==np.arange(len(q))[:,None])
            scores=direct.copy()
            for _ in range(3):
                scores=scores[neighbors].mean(axis=1)
            for how,a in [('single',direct),('graph',scores)]:
                a[silence[q]]=-2
                for j,name in enumerate(bank_votes):
                    v=a[:,j]
                    assert np.isfinite(v).all()
                    k=f'{enc}_{name}_{how}'
                    values[k]=v
                    values[k+'_balanced']=(v>np.median(v)).astype(int)
        for r in records:
            j=lookup[r['path']]
            v={k:x[j].item() for k,x in values.items()}
            out.append(dict(**r,new=int(where[r['path']]>=800),**v))
    with (ROOT/'blind.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
if __name__=='__main__':main()
