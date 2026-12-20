"""Grade the direct triplet comparison, its counterfactuals and arithmetic alternatives."""
from prepare import *
from choices import answers
from glimmer import soft
from metrics import *
sys.path.insert(0,str(T))
from score import detection_metrics,TARGETS

def build():
    check(HOME/'evidence.sha256')
    models=answers(HOME/'ratings')
    rows=jread(HOME/'arithmetic.json')
    for k,items in rows.items():
        for key,r in items.items():
            if k in DETECTION:
                prob=np.array([soft(models[f'{k}/{key}/{j}']['logits'])[0] for j in range(DETECTION[k])])
                scalar=np.clip((np.log(np.maximum(prob,1.e-8))-np.log(np.maximum(1.-prob,1.e-8)))/4.,-1.5,1.5)+.5
            else:
                a=np.array(models[f'{k}/{key}/-1']['logits'])
                prob=soft(a);scalar=np.clip((a-a.mean())/4.,-1.5,1.5)+.5
            hybrid=(np.array(r['fusion'])*6+scalar)/7
            r['pred'].update(glimmer=present(k,prob),wrong_assignment=present(k,np.roll(prob,1)),hybrid=present(k,hybrid))
    return rows

def grade(k,task,outputs):
    det=k in DETECTION
    rows=jread(D/(task+'.json'))
    labels=[]
    for v in reference(rows):
        answer=parse_choice_set(v,multiple=det)
        assert answer is not None and (det or len(answer)==1)
        labels.append(''.join(sorted(answer)).upper() or '-')
    ids=[r['id'] for r in rows]
    groups=np.array([Path(r['paths'][-1]).stem for r in rows])
    duplicate=np.array([r['paths'][-1] in r['paths'][:-1] for r in rows])
    cols=list(outputs[ids[0]]['pred'])
    pred={c:[outputs[key]['pred'][c] for key in ids] for c in cols}
    info=dict(n=len(rows),published=TARGETS.get(k),metric='macro_f1' if det else 'accuracy',unique=len(set(groups)),duplicates=int(duplicate.sum()))
    if det:
        # Reuse the original paired multilabel implementation with the current model as the pivot.
        scores=detection_metrics(k,labels,{('soft' if c=='glimmer' else c):v for c,v in pred.items()},groups)
        scores['glimmer']=scores.pop('soft')
        blank=np.equal(labels,'-')
        info['empty_count']=int(blank.sum())
        info['false_alarms_given_empty']={c:float(np.mean(np.not_equal(v,'-')[blank])) for c,v in pred.items()}
        for b in (True,False):
            ix=[i for i,r in enumerate(rows) if (len(r['paths'])>DETECTION[k]+1)==b]
            info['with_background' if b else 'without_background']={c:compute_dataset_level_metrics(
                [((', '.join(v[i]) if v[i]!='-' else 'None'),(', '.join(labels[i]) if labels[i]!='-' else 'None')) for i in ix],
                    'multilabel_detection')['macro_f1'] for c,v in pred.items()}
    else:
        hits={c:np.equal(v,labels) for c,v in pred.items()}
        scores=compare(hits,'glimmer',groups)
        for c,v in pred.items():
            assert abs(accuracy([CODE.index(q) for q in v],[CODE.index(q) for q in labels])-scores[c]['score'])<1.e-8
        if duplicate.any():info['excluding_duplicates']=compare({c:v[~duplicate] for c,v in hits.items()},'glimmer',groups[~duplicate])
    info['scores']=scores
    table=[dict(task=k,id=key,group=groups[i],duplicate=int(duplicate[i]),gold=labels[i],
        **{c:v[i] for c,v in pred.items()}) for i,key in enumerate(ids)]
    print(k,{c:round(a['score'],4) for c,a in scores.items()})
    return info,table
def main():
    blind=build()
    dest=HOME/'blind.json'
    if dest.exists():assert jread(dest)==blind
    else:save(dest,blind,True)
    freeze(HOME/'locked.sha256',[dest,HOME/'ratings/answers.sha256',ROOT/'metrics.py',T/'score.py'])
    report={};full=[]
    for k,t in NAMES.items():
        report[k],rows=grade(k,t,blind[k])
        full.extend(rows)
    save(HOME/'scores.json',report);csvout(HOME/'scored.csv',full)
    freeze(HOME/'scores.sha256',[HOME/'locked.sha256',HOME/'scores.json',HOME/'scored.csv'])
if __name__=='__main__':main()
