"""Score all rows, and the optional-background strata, with the release metric."""
from prepare import *
from choices import answers
from metrics import *
sys.path.insert(0,str(T))
from score import detection_metrics,TARGETS
def output():
    normalize();check(FOCUS/'evidence.sha256')
    info=jread(FOCUS/'evidence.json')
    lm=answers(FOCUS/'glimmer')
    merged={}
    for t,v in info.items():
        n=SIZES[t];out={}
        for i,row in v.items():
            pred=dict(row['preds'])
            used=[m for m in MODES if t!='dcase' or m!='neural']
            raw={m:lm[i+'|'+m]['top'] for m in used}
            choices=LETTERS[:n]
            def correct(c,shift=0):return '-' if c=='N' else choices[(choices.index(c)-shift)%n]
            pred['soft']=correct(raw['mixed'])
            pred['rotated']=correct(raw['cycle'],1)
            pred['wrong_binding']=correct(raw['cycle'])
            pred['ambient_lm']=correct(raw['ambient'])
            if t=='gibbon':pred['neural_lm']=correct(raw['neural'])
            # The same semantic evidence with both row orders, averaging probabilities after rebinding.
            def posterior(m):
                x=np.array(lm[i+'|'+m]['logits'])
                y=np.exp(x-x.max())
                return y/y.sum()
            p=posterior('mixed')
            q=posterior('cycle');q[:n]=np.roll(q[:n],-1)
            pred['stable_lm']=correct((choices+'N')[int(np.argmax(p+q))])
            out[i]=pred
        merged[t]=out
    store=FOCUS/'predictions.json'
    if store.exists():assert jread(store)==merged
    else:save(store,merged,True)
    freeze(FOCUS/'locked.sha256',[store,FOCUS/'glimmer/answers.sha256',FOCUS/'evidence.sha256'])
    return merged
def main():
    data=output()
    report={};table=[]
    for t,values in data.items():
        rows=jread(D/(T4[t]+'.json'))
        targets=reference(rows)
        sets=[parse_choice_set(s,multiple=True) for s in targets]
        n=SIZES[t]
        assert all(x is not None and x<=set(LETTERS[:n].lower()) for x in sets)
        gold=[''.join(sorted(x)).upper() or '-' for x in sets]
        pred={k:[values[r['id']][k] for r in rows] for k in next(iter(values.values()))}
        groups=[key(r['paths'][-1]) for r in rows]
        bg=[len(r['paths'])==n+2 for r in rows]
        status=detection_metrics(t,gold,pred,groups)
        strata={}
        for flag in (True,False):
            idx=[i for i,x in enumerate(bg) if x==flag]
            subpred={k:[p[i] for i in idx] for k,p in pred.items()}
            subgold=[gold[i] for i in idx]
            sub=detection_metrics(t,subgold,subpred,[groups[i] for i in idx])
            strata[str(flag)]=dict(n=len(idx),scores={k:v['score'] for k,v in sub.items()})
        agreement=float(np.mean(np.equal(pred['soft'],pred['rotated'])))
        item=dict(n=len(rows),metric='macro_f1',published=TARGETS[t],scores=status,with_background=strata,
                  multiple_answers=sum(len(x)>1 for x in gold),empty_targets=gold.count('-'),rotation_agreement=agreement)
        report[t]=item
        for i,r in enumerate(rows):
            table.append(dict(task=t,id=r['id'],audio=groups[i],background=int(bg[i]),gold=gold[i],**{k:v[i] for k,v in pred.items()}))
        print(t,agreement,{k:round(v['score'],4) for k,v in status.items()})
    save(FOCUS/'scores.json',report)
    for t in TYPES:csvout(FOCUS/(t+'.csv'),[r for r in table if r['task']==t])
if __name__=='__main__':main()

