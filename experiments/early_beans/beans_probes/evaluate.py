"""Join immutable predictions to the pinned official key, then compute conditional uncertainty."""
from pathlib import Path
from types import SimpleNamespace
from hashlib import sha256
from collections import Counter
import sys,json,csv
import numpy as np
from scipy.stats import rankdata,binomtest
from scipy.signal import convolve
from scipy.stats import hypergeom
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
sys.path[:0]=[str(ROOT),str(BASE/'beans_tier4/official')]
from predict import KEYS,check,read,TASKS
from beans_next.metrics import score_sample
from choose import release,choose
METHODS=list(KEYS.values())
def csvread(p):
    with p.open() as f:return list(csv.DictReader(f))
def auc(y,s):
    y=np.asarray(y,dtype=bool)
    p=int(y.sum());m=len(s)-p
    return float((rankdata(s)[y].sum()-p*(p+1)/2)/(p*m)) if p*m else None
def stats(rows,k):
    q=[r for r in rows if r[k]!='']
    if not q:return None
    y=np.array([r['gold'] for r in q])
    a=np.array([int(r[k]) for r in q])
    valid=a!=-1
    v=np.array([int(r.get(k+'_rating',r[k])) for r in q])
    p=int(y.sum());m=len(q)-p
    hits=int((a==y).sum());tp=int(((a==1)&(y==1)).sum());tn=int(((a==0)&(y==0)).sum())
    return dict(n=len(q),p=p,valid=int(valid.sum()),hits=hits,accuracy=hits/len(q),sensitivity=tp/p if p else None,
            specificity=tn/m if m else None,tp=tp,tn=tn,yes=int((a==1).sum()),auc=auc(y[valid],v[valid]))
def exact_permutation(rows,k):
    # Exact count distribution for random binary labels preserving each task's answer counts.
    if any(int(r[k])<0 for r in rows):return None
    pmf=np.ones(1)
    for t in TASKS:
        q=[r for r in rows if r['task']==t]
        a=sum(int(r[k]) for r in q);p=sum(r['gold'] for r in q)
        n=len(q);x=np.arange(max(0,a+p-n),min(a,p)+1)
        hits=n-a-p+2*x
        sub=np.zeros(n+1)
        sub[hits]=hypergeom.pmf(x,n,p,a)
        pmf=np.convolve(pmf,sub)
    actual=sum(int(r[k])==r['gold'] for r in rows)
    assert np.isclose(pmf.sum(),1)
    return float(min(1,pmf[actual:].sum()))
def paired(rows):
    cats=sorted({r['species'] for r in rows});loc={s:i for i,s in enumerate(cats)}
    allhit=np.array([[int(r[k])==r['gold'] for k in METHODS] for r in rows],int)
    byspecies=np.zeros((len(cats),4,1+len(METHODS)))
    for j,r in enumerate(rows):byspecies[loc[r['species']],TASKS.index(r['task'])]+=np.r_[1,allhit[j]]
    rng=np.random.default_rng(776411)
    b=[]
    for _ in range(100):
        w=rng.multinomial(len(cats),[1/len(cats)]*len(cats),size=200)
        counts=(w@byspecies.reshape(len(cats),-1)).reshape(200,4,-1)
        b.append(counts[:,:,1:]/counts[:,:,:1])
    draws=np.concatenate(b)
    boot=draws.mean(1)
    limits=lambda d:np.percentile(d,[2.5,97.5]).tolist()
    intervals={k:limits(boot[:,i]) for i,k in enumerate(METHODS)}
    diff={}
    for a,b in read(ROOT/'contrasts.json'):
        i=METHODS.index(a);j=METHODS.index(b)
        d=allhit[:,i]-allhit[:,j]
        gain,loss=int((d==1).sum()),int((d==-1).sum())
        diff[a+'-vs-'+b]=dict(gained=gain,lost=loss,delta=float(d.mean()),ci=limits(boot[:,i]-boot[:,j]),
            by_task={t:dict(delta=float(d[p*120:(p+1)*120].mean()),ci=limits(draws[:,p,i]-draws[:,p,j])) for p,t in enumerate(TASKS)})
    return intervals,diff
def main():
    for f in ['locked.sha256','responses.sha256','blind.sha256']:check(f)
    rows=csvread(ROOT/'blind.csv');meta={r['id']:r for r in release()}
    sample,ref,_=choose()
    assert sample==read(ROOT/'manifest.json') and ref==read(ROOT/'reference.json')
    assert len(rows)==len({r['path'] for r in rows})==480
    official_count=0
    for r,q in zip(rows,sample,strict=True):
        assert all(r[k]==v for k,v in q.items())
        item=meta[r['id']];details=json.loads(item['metadata'])
        y=item['messages'][1]['content'].strip()
        assert y in ('Yes','No') and item['audio_paths']==[r['path']]
        r.update(gold=int(y=='Yes'),species=details['species'],taxon=details['class'],source=item['source_datasets'][0])
        for k in METHODS+['pitch']:
            if r[k]=='':continue
            ans={1:'Yes',0:'No',-1:'unknown'}[int(r[k])]
            z=score_sample(SimpleNamespace(labels=y,metadata={}),post=SimpleNamespace(text=ans),raw_predictions=[ans],task_type='presence_binary')
            assert z['top1_accuracy']==int(ans==y)
            official_count+=1
    assert all(sum(r['gold'] for r in rows if r['task']==t)==60 for t in TASKS)
    ci,diffs=paired(rows)
    data=dict(n=len(rows),species=len({v['species'] for v in rows}),official=official_count,tasks=TASKS,methods={},contrasts=diffs,
             strata={t:dict(Counter(v['taxon'] for v in rows if v['task']==t and not v['gold'])) for t in TASKS})
    for k in METHODS+['pitch']:
        a=stats(rows,k)
        sub={t:stats([v for v in rows if v['task']==t],k) for t in TASKS}
        a['by_task']=sub
        a['mean_auc']=float(np.mean([v['auc'] for v in sub.values() if v is not None]))
        if k!='pitch':
            a['ci']=ci[k]
            a['permutation_p']=exact_permutation(rows,k)
            a['nonbird_negatives']=stats([r for r in rows if r['taxon']!='Aves' and not r['gold']],k)
        data['methods'][k]=a
        print(k,' '.join(f"{v['accuracy']*100:5.1f}" if v else '     ' for v in sub.values()),'hits',a['hits'],'acc',round(a['accuracy']*100,2),'AUROC',round(a['mean_auc'],3),'yes',a['yes'])
    for k,v in diffs.items():
        print(k,v['gained'],v['lost'],'delta',round(v['delta']*100,2),np.round(100*np.array(v['ci']),2).tolist())
    print('distinct species',data['species'],'official answers',official_count,'negative counts',data['strata'])
    (ROOT/'summary.json').write_text(json.dumps(data,indent=1)+'\n')
    with (ROOT/'scored.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
