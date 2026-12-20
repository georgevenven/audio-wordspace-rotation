"""Counterfactual answer tests plus the deterministic and probabilistic acoustic decoders."""
from bind import *
from metrics import *
import itertools
def solve(x):
    counts=np.bincount(x,minlength=4)
    seen=set()
    for i in x:
        if i in seen:repeated=i;break
        seen.add(i)
    unique=[i for i in x if counts[i]==1]
    return {'second':int(x[1]),'single':int(unique[0] if unique else counts.argmin()),'first_repeat':int(repeated)}
def hypotheses():
    valid=[x for x in itertools.product(range(4),repeat=7) if sorted(Counter(x).values())==[1,2,2,2]]
    assert len(valid)==2520
    lookup={q:np.eye(4)[[solve(x)[q] for x in valid]] for q in ASK}
    return np.array(valid),lookup
def post(p,valid,lookup):
    q=np.log(np.clip(p,1.e-8,1.))
    prob=softmax(q[np.arange(7),valid].sum(1))
    return {k:int(np.argmax(prob@labels)) for k,labels in lookup.items()}
def checkitems():
    check(EXP/'predictions.sha256')
    check(EXP/'ideal.sha256')
    check(EXP/'inputs.sha256')
    check(EXP/'design.sha256')
    items={**read_rows(EXP/'predictions.jsonl'),**read_rows(EXP/'ideal.jsonl')}
    true=jread(EXP/'key.json')
    evidence=jread(EXP/'evidence.json')
    assert len(items)==len(true)*(len(MODES)+1)*len(ASK)
    for k,mode,q in items:
        src=evidence[k] if mode!='ideal' else dict(soft=np.eye(4)[true[k]['labels']])
        _,p=frame(src,mode)
        assert H(np.ascontiguousarray(p,dtype='f').tobytes())==items[k,mode,q]['evidence_sha']
    return items,true,evidence
def readout():
    items,true,ev=checkitems()
    valid,lookup=hypotheses()
    rows=[]
    for k,record in true.items():
        y=np.array(record['labels'])
        p=np.array(ev[k]['soft'])
        gold=solve(y)
        assert set(np.bincount(y))=={1,2} and y[1]!=y[5]
        for q in ASK:
            a={m:'ABCD'.index(items[k,m,q]['top']) for m in MODES+['ideal']}
            r=dict(episode=k,block=record['block'],query=q,truth=gold[q],
                   reverse_truth=solve(y[::-1])[q],rebind_truth=(gold[q]+1)%4,**a)
            for m in ['soft','songmae','dasheng']:
                v=np.array(ev[k][m])
                r[m+'_rule']=solve(v.argmax(1))[q]
                r[m+'_posterior']=post(v,valid,lookup)[q]
            rows.append(r)
    csvout(EXP/'scored.csv',rows)
    report={}
    for which in [*ASK,'mean']:
        part=[r for r in rows if r['query']==which or which=='mean']
        names=list(rows[0])[6:]
        x={n:np.array([r[n] for r in part]) for n in rows[0] if n not in ['episode','query']}
        for n in ['truth','reverse_truth','rebind_truth']:assert np.all(np.bincount(x[n])==len(part)//4)
        correct={n:x[n]==x['truth'] for n in names}
        for m in ['reverse','rebind']:correct[m]=x[m]==x[m+'_truth']
        correct['wrong_mapping']=x['rebind']==x['truth']
        stats=compare(correct,'soft',x['block'])
        changed=x['reverse_truth']!=x['truth']
        flips=x['reverse']!=x['soft']
        checks=dict(synonym_agreement=float(np.mean(x['soft']==x['synonyms'])),
                    cyclic_agreement=float(np.mean((x['soft']+1)%4==x['rebind'])),
                    reversal_changes=int(changed.sum()),reversal_flips=float(flips.mean()),
                    follows_reversal=float(np.mean(flips==changed)),
                    both_orders_correct=float(np.mean(correct['soft']&correct['reverse'])))
        if changed.any():
            checks['moved_both_correct']=float(np.mean((correct['soft']&correct['reverse'])[changed]))
            checks['moved_flip_rate']=float(flips[changed].mean())
        report[which]=dict(scores=stats,interventions=checks)
        print(which,{n:round(stats[n]['score'],3) for n in ['soft','hard','ideal','neutral','reverse','rebind','synonyms','wrong_mapping','soft_rule','soft_posterior']},flush=True)
    report['event_match']={k:float(np.mean([np.equal(np.argmax(ev[key][k],1),x['labels']) for key,x in true.items()])) for k in ['soft',*VIEWS]}
    save(EXP/'scores.json',report)
if __name__=='__main__':readout()
