"""Verify all predictions and their dependencies before matching official answers."""
from observe import *
from prepare import ARMS, MODES
from choices import answers
from narrator import complete
from metrics import *
from beans_next.metrics.captioning import cider_corpus_mean_normalized
from beans_next.post_process.answers import clean_answer, CALL_TYPES, parse_call_types

REPORTS=M/'reports'
def finish(t,rows,gold,preds,metric,stats,**extra):
    report=dict(n=len(rows),files=len({stem(r) for r in rows}),metric=metric,scores=stats,**extra)
    table=[dict(id=r['id'],audio=stem(r),gold=gold[i],**{k:v[i] for k,v in preds.items()}) for i,r in enumerate(rows)]
    REPORTS.mkdir(exist_ok=True)
    csvout(REPORTS/(t+'.csv'),table)
    save(REPORTS/(t+'.json'),report)
    print(t,metric,len(rows),{k:round(v['score'],5) for k,v in stats.items()})
    return report

def multiple(t,paths,pivot):
    rows=records(t)
    output={k:answers(p) for k,p in paths.items()}
    preds={m:[rec[r['id']]['top'].upper() for r in rows] for m,rec in output.items()}
    assert all(len(v)==len(rows) for v in output.values())
    freeze(M/(t+'.sha256'),[p/'answers.sha256' for p in paths.values()])
    gold=letters(rows,reference(rows))
    stats=compare({k:np.equal(v,gold) for k,v in preds.items()},pivot,[stem(x) for x in rows])
    for k,p in preds.items():
        assert abs(accuracy_official(rows,p,gold)-stats[k]['score'])<1e-10
    return finish(t,rows,gold,preds,'accuracy',stats,primary=pivot)

def baseline(which):
    return {q:ROOT/'transfer'/which/q for q in ('text','neural','direct','mismatch')}
def general():
    crow={k:C/'runs'/k for k in ('neural','text','duration','mel','decoder','render','swapped')}
    multiple('crow-description',dict(aligned=I/'runs/crow_aligned',**crow),'aligned')
    more={'initial_'+k:v for k,v in baseline('description').items()}
    multiple(DESC,{**{k:M/'general'/k for k in MODES},**more},'notes')
def behavior():
    multiple(BEHAV,dict(notes_names=M/'behavior',**baseline('behavior')),'notes_names')

def call_outputs():
    paths={arm:M/'calls'/arm for arm in ARMS}
    replies={arm:answers(p) for arm,p in paths.items()}
    assert all(len(v)==8560 for v in replies.values())
    for v in replies.values():assert all(r['symbols']==['Yes','No'] for r in v.values())
    assert CATS==list(CALL_TYPES) and parse_call_types('None')==set()
    output={}
    for t in CALLS:
        ids=[r['id'] for r in records(t)]
        if t!=CALLS[-1]:
            pred={arm:[v[i]['top'] for i in ids] for arm,v in replies.items()}
            pred.update(always_yes=['Yes']*len(ids),always_no=['No']*len(ids))
        else:
            def categories(v,i):
                return ', '.join(x for j,x in enumerate(CATS) if v[i+'|'+str(j)]['top']=='Yes') or 'None'
            pred={arm:[categories(v,i) for i in ids] for arm,v in replies.items()}
            pred.update(always_all=[', '.join(CATS)]*len(ids),always_none=['None']*len(ids))
        output[t]=pred
    dest=M/'call_predictions.json'
    if dest.exists():assert jread(dest)==output
    else:save(dest,output,True)
    freeze(M/'call_predictions.sha256',[dest,*[p/'answers.sha256' for p in paths.values()]])
    return output

def flags(values):
    parsed=[parse_call_types(s) for s in values]
    assert all(v is not None and v<=set(CATS) for v in parsed)
    return np.array([[k in v for k in CATS] for v in parsed])
def multilabel(pred,gold,groups):
    truth=flags(gold)
    agg={}
    raw=[]
    for k,v in pred.items():
        x=flags(v)
        score=compute_dataset_level_metrics(list(zip(v,gold,strict=True)),task_type='multilabel_classification')['macro_f1']
        n=2*(x & truth).astype(float)
        d=x.astype(float)+truth
        per=n.sum(0)/np.maximum(1,d.sum(0))
        assert abs(score-per.mean())<1.e-10
        raw.append(np.stack([n,d],axis=-1))
        by={label:dict(f1=float(per[j]),positive=int(truth[:,j].sum()),predicted=int(x[:,j].sum()),tp=int((x[:,j]&truth[:,j]).sum())) for j,label in enumerate(CATS)}
        agg[k]=dict(n=len(v),score=score,per_class=by,exact_set_accuracy=float(np.all(x==truth,axis=1).mean()))
    b=boot_means(np.stack(raw,axis=1).reshape(len(gold),-1),groups,n=4999).reshape(-1,len(pred),len(CATS),2)
    ratios=np.divide(b[...,0],b[...,1],out=np.zeros_like(b[...,0]),where=b[...,1]>0).mean(-1)
    for j,k in enumerate(pred):
        agg[k].update(ci95=interval(ratios[:,j]),diff_ci95=interval(ratios[:,list(pred).index('full')]-ratios[:,j]))
    return agg
def calls():
    output=call_outputs()
    for t,pred in output.items():
        rows=records(t)
        gold=reference(rows)
        groups=[stem(r) for r in rows]
        if t==CALLS[-1]:
            stats=multilabel(pred,gold,groups)
            metric='macro_f1'
        else:
            gold=[z.strip().rstrip('.').title() for z in gold]
            assert set(gold)=={'Yes','No'}
            stats=compare({k:np.equal(v,gold) for k,v in pred.items()},'full',groups)
            metric='accuracy'
            for k,v in pred.items():
                assert abs(top1_accuracy(v,gold)-stats[k]['score'])<1e-10
                x=np.equal(v,'Yes');y=np.equal(gold,'Yes')
                stats[k].update(sensitivity=float(x[y].mean()),specificity=float((~x[~y]).mean()),predicted_yes=int(x.sum()),true_yes=int(y.sum()))
        finish(t,rows,gold,pred,metric,stats,primary='full')

def caption(t):
    assert t in [T1CAP,T2CAP]
    rows=records(t)
    rec=complete(M/t)
    raw=jread(M/t/'raw.json')
    assert rec.keys()==raw.keys()=={r['id'] for r in rows}
    pred={'glimmer':[rec[r['id']]['text'] for r in rows],'raw':[raw[r['id']] for r in rows]}
    freeze(M/(t+'.sha256'),[M/t/'answers.sha256',M/t/'raw.json'])
    gold=reference(rows)
    stats={}
    for k,p in pred.items():
        texts=[clean_answer(s) for s in p]
        score=cider_corpus_mean_normalized(texts,gold)
        stats[k]=dict(n=len(p),nonempty=sum(bool(x) for x in texts),distinct=len(set(texts)),score=100*float(score))
    stats['glimmer'].update(capped=sum(r['generated']==128 for r in rec.values()),empty_generation=sum(r['generated']==0 for r in rec.values()))
    finish(t,rows,gold,pred,'cider_x100',stats,primary='glimmer')

if __name__=='__main__':
    for key in sys.argv[1:] or ['general','behavior','calls',T1CAP,T2CAP]:
        if key in (T1CAP,T2CAP):caption(key)
        else:{'general':general,'behavior':behavior,'calls':calls}[key]()

