"""Compute paired uncertainty and shuffled-label checks on the fixed unshown evaluation."""
from pathlib import Path
import json,sys
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from evaluate import csvread,TASKS,check_hash,read
DRAWS=10000
def ci(a):
    return np.percentile(a,[2.5,97.5]).tolist()
def bootstrap(rows):
    # One resampling weight per focal species, shared across recordings and tasks.
    cols=['perch_group','perch_single','song_group','song_single','perch_group_rank','perch_single_rank',
          'song_group_rank','song_single_rank','perch_group_excess','perch_single_excess','species_head']
    species=sorted({r['species'] for r in rows})
    key={s:i for i,s in enumerate(species)}
    hits=np.zeros((len(species),4,1+len(cols)),float)
    for q in rows:
        j=key[q['species']];t=TASKS.index(q['task'])
        hits[j,t]+=[1]+[int(q[c])==int(q['gold']) for c in cols]
    rng=np.random.default_rng(99251)
    aggregate=hits.sum(axis=0)
    actual=aggregate[:,1:]/aggregate[:,0:1]
    chunks=[]
    for rep in range(DRAWS//100):
        weights=rng.multinomial(len(species),[1/len(species)]*len(species),size=100)
        sample=(weights@hits.reshape(len(species),-1)).reshape(100,4,-1)
        chunks.append(sample[:,:,1:]/sample[:,:,:1])
    samples=np.concatenate(chunks)
    out={}
    for i,column in enumerate(cols):
        out[column]=dict(macro=float(actual[:,i].mean()),interval=ci(samples[:,:,i].mean(1)))
    for a,b in [(0,1),(2,3),(4,5),(6,7),(8,9),(0,2),(0,10),(8,10)]:
        diff=samples[:,:,a]-samples[:,:,b]
        name=cols[a]+'__vs__'+cols[b]
        out[name]=dict(macro=float(np.mean(actual[:,a]-actual[:,b])),interval=ci(diff.mean(1)),
             tasks={t:dict(difference=float(actual[j,a]-actual[j,b]),interval=ci(diff[:,j])) for j,t in enumerate(TASKS)})
    return out
def conditional(rows,k):
    r=np.load(ROOT/(k+'_readout.npz'))
    W=r['W'];g=r['grouped'];s=r['individual']
    # Each file receives the same single four-way decision across every task.
    weights=np.zeros((len(W)+1,5))
    indices={p:j for j,p in enumerate(r['paths'])}
    for t,task in enumerate(TASKS):
        q=[x for x in rows if x['task']==task]
        for x in q:
            i=indices.get(x['path'],len(W))
            if x['gold']=='1':weights[i,t]+=1/(4*len(q))
            else:
                weights[i,:]+=1/(4*len(q));weights[i,t]-=1/(4*len(q))
    const=weights[-1,4]
    def score_many(v):
        b=len(v)
        z=(W@v.transpose(1,0,2).reshape(27,-1)).reshape(len(W),b,4)
        pred=z.argmax(2)
        return np.sum(np.take_along_axis(weights[:-1],pred,axis=1),axis=0)+const
    real,sep=score_many(np.stack([g,s]))
    expected=read(ROOT/'summary.json')['unshown']['methods']
    assert abs(real-expected[k+'_group']['macro'])<1e-9 and abs(sep-expected[k+'_single']['macro'])<1e-9
    rng=np.random.default_rng(14234)
    byperm=[];paired=[]
    for _ in range(DRAWS//100):
        perm=rng.permuted(np.tile(np.arange(27),(100,1)),axis=1)
        byperm.extend(score_many(g[perm]))
        swap=rng.integers(0,2,(100,27,1))
        left=np.where(swap,g,s)
        right=np.where(swap,s,g)
        paired.extend(score_many(left)-score_many(right))
    a=np.array(byperm);v=np.asarray(paired)
    return dict(n=DRAWS,actual=float(real),control=float(sep),group_shuffle_mean=float(np.mean(a)),
        group_shuffle_ci=ci(a),group_shuffle_at_least=int((a>=real-1e-12).sum()),
        group_shuffle_p=float((1+(a>=real-1e-12).sum())/(1+DRAWS)),
        paired_swap_ci=ci(v),paired_swap_p=float((1+(np.abs(v)>=abs(real-sep)-1e-12).sum())/(1+DRAWS)))
def main():
    check_hash('blind.sha256');check_hash('corrections.sha256')
    rows=csvread(ROOT/'scored.csv')
    for r,s in zip(rows,csvread(ROOT/'extra_blind.csv'),strict=True):
        assert r['id']==s['id']
        r.update(s)
    rows=[q for q in rows if q['shown']=='0']
    out={'bootstrap':bootstrap(rows)}
    for k,v in out['bootstrap'].items():
        print(k,round(v['macro']*100,2),np.round(100*np.array(v['interval']),2),flush=True)
    for k in ['perch','song']:
        out[k]=conditional(rows,k)
        print(k,out[k],flush=True)
    (ROOT/'inference.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':main()
