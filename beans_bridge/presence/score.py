"""Complete four equal-weight binary tasks, keeping prior experiments outside the predictor."""
from choices import answers
from metrics import *
from scipy.special import expit
import math
PUBLISHED=dict(zip(LABELS,[.915,.964,.879,.934]))
def blind():
    source=P/'runs/names';records=answers(source)
    rows={t:jread(D/(t+'.json')) for t in LABELS}
    scores=jread(P/'odds.json')
    values={}
    for k,v in scores.items():
        a=records[k]
        assert a['symbols']==['Yes','No']
        lm=a['logits'][0]-a['logits'][1]
        values[k]=dict(**{m:x>0 for m,x in v.items()},names=lm>0,
            selective=(lm>0 if abs(v['tta'])<=np.log(3) else v['tta']>0),
            combined=v['tta']+.5*lm>0)
        values[k]={m:bool(x) for m,x in values[k].items()}
    assert len(values)==4940
    save(P/'blind.json',values,True)
    freeze(P/'locked.sha256',[P/'blind.json',source/'inputs.sha256',source/'answers.sha256',Path(__file__),ROOT/'metrics.py'])
    return rows,values
def main():
    groups,values=blind()
    summary={};table=[];macro={};all_hits=[]
    for t,rows in groups.items():
        ref=reference(rows);y=np.array([s.strip().lower().rstrip('. ' ) for s in ref])
        assert set(y)=={'yes','no'},(t,Counter(y).most_common(5))
        gold=y=='yes'
        methods=list(next(iter(values.values())))
        q=[r['paths'][0] for r in rows]
        hits={k:np.array([values[r['id']][k] for r in rows])==gold for k in methods}
        info=compare(hits,'native',q)
        for k,v in hits.items():
            pred=np.where(v,gold,~gold)
            a=top1_accuracy(['yes' if x else 'no' for x in pred],list(y))
            assert abs(a-v.mean())<1e-10
            info[k].update(sensitivity=float(v[gold].mean()),specificity=float(v[~gold].mean()),yes=int(pred.sum()))
            macro.setdefault(k,[]).append(a)
        print(t,len(rows),'published',PUBLISHED[t],{k:round(s['score'],4) for k,s in info.items()})
        summary[t]=dict(n=len(rows),positive=int(gold.sum()),published=PUBLISHED[t],methods=info)
        for j,r in enumerate(rows):
            table.append(dict(task=t,id=r['id'],audio=Path(q[j]).stem,gold=int(gold[j]),**{k:int(v) for k,v in values[r['id']].items()}))
    macro={k:float(np.mean(v)) for k,v in macro.items()}
    print('macro','published',np.mean(list(PUBLISHED.values())),{k:round(v,5) for k,v in macro.items()})
    # Cluster by unique recording, including across tasks. Equal-weight task means.
    rr=[r['audio'] for r in table];names=list(macro)
    z=np.zeros((len(rr),len(LABELS),len(names)+1))
    for i,r in enumerate(table):
        j=LABELS.index(r['task']);z[i,j]=[int(r[m]==r['gold']) for m in names]+[1]
    boot=boot_means(z.reshape(len(rr),-1),rr,n=4999).reshape(-1,len(LABELS),len(names)+1)
    means=(boot[:,:,:-1]/boot[:,:,-1:]).mean(axis=1)
    aggregate={k:dict(score=macro[k],ci95=interval(means[:,i]),delta_to_native_ci95=interval(means[:,i]-means[:,names.index('native')])) for i,k in enumerate(names)}
    save(P/'scores.json',dict(tasks=summary,average=aggregate,published_mean=float(np.mean(list(PUBLISHED.values())))))
    csvout(P/'scored.csv',table)
if __name__=='__main__':main()
