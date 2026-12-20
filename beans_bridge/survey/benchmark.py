"""Verify official Accuracy and F1 with a second implementation. No keys are used for self-tests."""
from common import *
from collect import SETTINGS
import numpy as np
from functools import lru_cache
import sys,ast,math
sys.path.insert(0,str(ROOT/'field'))
from evaluator import evaluator,VENDOR
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score


@lru_cache(maxsize=1)
def scoring():
    env=evaluator()
    for f in [accuracy_score,f1_score,precision_score,recall_score]:
        env[f.__name__]=f
    # The exact source hash has already been verified in field/evaluator.py.
    module=VENDOR/'evaluate.py'
    node,=[v for v in ast.parse(module.read_text()).body
           if isinstance(v,ast.FunctionDef) and v.name=='_evaluate_classification']
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(module),'exec'),env)
    return env


def distance_audit(raw,truth,converted):
    from Levenshtein import distance
    strings=sorted(set(truth))
    matches={s:[s] for s in strings}
    for p in sorted(set(raw)-set(truth)):
        distances=np.array([distance(p,label) for label in strings])
        matches[p]=[strings[i] for i in np.flatnonzero(distances==np.min(distances))]
    margin=[];possible=[];ambiguous=0
    by_raw={}
    for p,y,pred in zip(raw,truth,converted,strict=True):
        names=matches[p]
        assert pred in names
        if len(names)>1:ambiguous+=1
        margin.append(y in names and len(names)==1)
        possible.append(y in names)
        by_raw.setdefault(p,Counter())[y]+=1
    # Each string resolves to one answer consistently. These are conservative bounds across tie policies.
    lo=hi=0
    for p,count in by_raw.items():
        correct=[count[q] for q in matches[p]]
        lo+=min(correct)
        hi+=max(correct)
    return dict(multiple_nearest=ambiguous,bounds=[lo/len(raw),hi/len(raw)],
        independent_row_bounds=[float(np.mean(margin)),float(np.mean(possible))])


def detect_matrix(x,labels):
    lookup={s:i for i,s in enumerate(labels)}
    mask=np.zeros((len(x),len(labels)),np.uint8)
    for i,s in enumerate(x):
        if s.lower()=='none':continue
        for token in s.split(','):
            if token.strip() in lookup:
                mask[i,lookup[token.strip()]]=1
    return mask


def detection_score(raw,processed,y):
    # The evaluator infers class names by splitting the non-empty ground-truth strings.
    labels=sorted({s.strip() for z in y if z.lower()!='none' for s in z.split(',')})
    assert labels
    true=detect_matrix(y,labels)
    def compute(pred):
        hits=detect_matrix(pred,labels)
        inter=(hits*true).sum(0)
        f=2.*inter/np.maximum(1,(hits+true).sum(0))
        return dict(macro=float(f.mean()),exact=float((hits==true).all(1).mean()),
               classes=labels,by_class=f.tolist(),pred=hits.sum(0).tolist(),
               ref=true.sum(0).tolist(),tp=inter.tolist())
    result=compute(processed)
    result['raw']=compute(raw)['macro']
    return result


def score(name,raw,y):
    assert len(raw)==len(y)>0
    env=scoring()
    scope=SETTINGS[name]['task']
    frame=env['pd'].DataFrame(dict(dataset_name=name,prediction=raw,label=y))
    answers=env['compute_metrics'](frame)
    assert set(answers)=={name},answers
    result=answers[name]
    processed=env['EvalPostProcessor'](set(y),scope)(raw)
    changed=sum(x!=v for x,v in zip(raw,processed))
    if scope=='classification':
        correct=np.array(processed)==np.array(y)
        literal=np.array(raw)==np.array(y)
        top=[s in [v.strip() for v in target.split(',')] for s,target in zip(processed,y)]
        assert abs(result['Accuracy']-correct.mean())<1.e-12
        assert abs(result['Top-1 Accuracy']-np.mean(top))<1.e-12
        stats=dict(official=float(correct.mean()),metric='accuracy',raw=float(literal.mean()),
            top1=float(np.mean(top)),exact_count=int(correct.sum()),literal_count=int(literal.sum()),
            gained=int((correct&~literal).sum()),lost=int((~correct&literal).sum()),
            **distance_audit(raw,y,processed))
    else:
        assert scope=='detection'
        metrics=detection_score(raw,processed,y)
        assert abs(result['F1']-metrics['macro'])<1.e-10
        stats=dict(official=metrics['macro'],metric='f1',**metrics)
    return dict(n=len(y),changed=changed,**stats),processed


def selftest():
    rng=np.random.default_rng(6177)
    for name,meta in SETTINGS.items():
        labels=meta['labels']
        values=labels*2
        truth=list(values)
        if meta['task']=='detection':
            labels=[v for v in labels if v!='None']
            truth+=['None']*7
            if len(labels)>1:truth+=[', '.join(labels[:2])]*3
        raw=rng.permutation(truth).tolist()
        result,_=score(name,truth,truth)
        assert result['official']==result['raw']==1.,(name,result)
        other,_=score(name,raw,truth)
        print(name,'self',result['official'],'permutation',round(other['official'],3))
    r,_=score('cbi',['ab','ab','bat'],['aa','abz','bat'])
    assert r['bounds']==[2/3,2/3] and r['multiple_nearest']==2
    r,_=score('cbi',['xxxxxx','xxxxxx','xxxxxx'],['fox','fox','bat'])
    assert r['bounds'][0]<=r['official']<=r['bounds'][1]


if __name__=='__main__':
    selftest()
