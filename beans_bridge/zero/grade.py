"""Precommit all decisions before opening the BEANS-Zero label sidecars."""
from view import *
from choices import answers
from metrics import compare,boot_means,csvout,interval
from collect_release import digest
from types import SimpleNamespace
import pyarrow.parquet as pq
import ast
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score
from typing import Iterable

PAPER={FINCH:[1160,.658,.501],CALL:[1000,.870,.882],LIFE:[466,.794,.753]}
VENDOR=HOME/'scorer/beans_zero/evaluate.py'
VENDOR_SHA='3de190357ceaa109f5beaed43bb9ae11d3b08bd13c5ffcdd5944750ef4e2cdac'

def official():
    # Isolate the exact official classification function without importing its Java caption dependencies.
    assert digest(VENDOR)==VENDOR_SHA
    node,=[v for v in ast.parse(VENDOR.read_text()).body if isinstance(v,ast.FunctionDef) and v.name=='_evaluate_classification']
    context=dict(eval_cfg=SimpleNamespace(classification_score_average='weighted'),Iterable=Iterable,
        accuracy_score=accuracy_score,f1_score=f1_score,precision_score=precision_score,recall_score=recall_score)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(VENDOR),'exec'),context)
    return context['_evaluate_classification']

def classify(t,token,mode):
    if t==LIFE:
        j=('ABC'.index(token)-int(mode=='rotate'))%3
        return LAB[t][j]
    assert token in LAB[t]
    return token

def assemble():
    check(Z/'echo.sha256');check(V/'answers.sha256')
    images,job=read()
    deps=[Z/'echo.sha256',V/'answers.sha256',Path(__file__)]
    everything={}
    for t in SETTINGS:
        p=Z/'text'/t
        decisions=answers(p)
        aids=jread(p/'arithmetic.json')['rows']
        rows=jread(Z/(t+'.json'))
        deps.append(p/'answers.sha256')
        record={}
        for k,r in rows.items():
            pred={x:classify(t,decisions[k+'|'+x]['top'],x) for x in ARMS[t]}
            pred['text']=classify(t,decisions['prior']['top'],'prior')
            pred.update(aids[k])
            pred.update({'only_'+m:m for m in LAB[t]})
            if t==FINCH:
                assert r['prompt']==job['prompt']
                pred.update({'image_'+m:images[k,m]['top'] for m in MODES_IMG})
                pred['image_blank']=images['blank','blank']['top']
            assert set(pred.values())<=set(LAB[t])
            record[k]=pred
        assert len(record)==len(aids)==(len(decisions)-1)//len(ARMS[t])
        everything[t]=record
        print(t,len(record),'items',len(next(iter(record.values()))),'methods')
    dest=Z/'locked.json'
    if dest.exists():assert jread(dest)==everything
    else:save(dest,everything,True)
    freeze(Z/'locked.sha256',[dest,*deps])

def key_data():
    check(Z/'locked.sha256'); check(Z/'release.sha256')
    labels={}
    for i,q in enumerate(jread(Z/'origin.json')['shards']):
        p=SUBSET/str(i)/'labels.parquet'
        assert q['sealed']==digest(p)
        table=pq.read_table(p)
        for r in table.to_pylist():
            k=r['key'];assert k not in labels
            labels[k]=r['output']
    return labels

def summary(truth,pred,groups,flags):
    idx=np.flatnonzero(flags)
    if not len(idx):return dict(n=0)
    g=truth[idx];cats=sorted(set(g.tolist()))
    rates={};balanced={}
    for name,v in pred.items():
        hit=(g==v[idx])
        rates[name]=float(hit.mean())
        balanced[name]=float(np.mean([hit[g==p].mean() for p in cats]))
    return dict(n=len(g),unique=len(set(groups[idx])),counts=dict(Counter(g.tolist())),scores=rates,
                balanced_accuracy=balanced if len(cats)==2 else None)

def evaluate(t,values,key):
    rows=jread(Z/(t+'.json'));ids=list(rows)
    assert list(values)==ids
    y=np.asarray([key[i] for i in ids])
    assert set(y)==set(LAB[t]),(t,Counter(y))
    obs={k:np.asarray([values[i][k] for i in ids]) for k in values[ids[0]]}
    group=np.asarray([r['audio'] for r in rows.values()])
    n=len(y)
    score=official()
    correct={name:y==v for name,v in obs.items()}
    paired=compare(correct,'neural',group)
    for m,v in obs.items():
        s=score(v.tolist(),y.tolist())
        assert abs(s['Accuracy']-paired[m]['score'])<1e-10 and s['Accuracy']==s['Top-1 Accuracy']
        paired[m]['counts']=dict(Counter(v.tolist()))
        paired[m]['class_accuracy']={k:float((v[y==k]==k).mean()) for k in LAB[t]}
    unique=np.zeros(n,bool);unique[np.unique(group,return_index=True)[1]]=True
    summary_item=dict(n=n,table_n=PAPER[t][0],tasks=PAPER[t][1:],metric='accuracy',
        distribution=dict(Counter(y.tolist())),scores=paired,unique=summary(y,obs,group,unique))
    if t==FINCH:
        bucket=np.array([r['frames']==32000 for r in rows.values()])
        counts=np.array([x['neural']['events'] for x in jread(Z/(t+'-echo.json')).values()])
        summary_item.update(
            image_joint=compare({k:v for k,v in correct.items() if k.startswith('image_')},'image_joint',group),
            subtype={name:summary(y,obs,group,select) for name,select in {
             'exact_2s':bucket,'other_length':~bucket,'count_below_6':counts<6,'count_6_and_up':counts>=6,
             'exact_and_below':bucket & (counts<6),'exact_and_above':bucket & (counts>=6),
             'long_and_below':~bucket & (counts<6),'long_and_above':~bucket & (counts>=6)}.items()},
            duration_agreement={m:float((v==obs['duration']).mean()) for m,v in obs.items()})
    csvfile=Z/(t+'-scored.csv')
    csvout(csvfile,[dict(key=i,id=rows[i]['id'],audio=group[j],samples=rows[i]['frames'],gold=y[j],**values[i]) for j,i in enumerate(ids)])
    print(t,n,Counter(y),{k:round(v['score'],4) for k,v in paired.items()})
    return summary_item,csvfile
def grade():
    labels=key_data()
    table=jread(Z/'locked.json')
    stats={};deps=[Z/'locked.sha256',ROOT/'metrics.py']
    for t,items in table.items():
        s,p=evaluate(t,items,labels)
        stats[t]=s;deps.append(p)
    save(Z/'scores.json',stats)
    freeze(Z/'scores.sha256',[Z/'scores.json',*deps])

def test():
    fn=official()
    for name in LAB:
        y=LAB[name]*2
        no=np.roll(LAB[name],1).tolist()*2
        assert fn(y,y)['Accuracy']==1. and fn(no,y)['Accuracy']==0.
        assert fn(y[:len(y)//2]+no[len(y)//2:],y)['Accuracy']==.5
        print(name,len(y),'classification parity')
    assert classify('lifestage','A','rotate')=='nestling'

if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:
        assemble()
        grade()
