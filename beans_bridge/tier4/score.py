"""Score the locked six thousand model evaluations with the official metric and a second implementation."""
from decode import *
from metrics import *
TARGETS={'crow':.715,'otter':.645,'unseen':.65,'dcase':.452,'gibbon':.243}
def bitstr(x):return 'None' if x=='-' else ', '.join(x)
def bits(v,n):return np.array([[c in x for c in LETTERS[:n]] for x in v]).astype(float)
def f1(t,s):
    return np.mean(2*t/np.maximum(s,1),axis=-1)
def detection_metrics(name,gold,pred,groups):
    n=DETECT[name]
    truth=bits(gold,n)
    keys=list(pred);p=np.stack([bits(pred[k],n) for k in keys],axis=1)
    tp=p*truth[:,None,:];den=p+truth[:,None,:]
    score=f1(tp.sum(0),den.sum(0))
    # Shared query-level bootstrap, retaining all classes and zeros if no positives remain.
    counts=np.concatenate([tp,den],axis=2).reshape(len(gold),-1)
    b=boot_means(counts,groups,n=9999).reshape(-1,len(keys),2*n)*len(gold)
    u=f1(b[:,:,:n],b[:,:,n:]);out={};j=keys.index('soft')
    for i,k in enumerate(keys):
        pairs=[(bitstr(x),bitstr(y)) for x,y in zip(pred[k],gold,strict=True)]
        off=compute_dataset_level_metrics(pairs,'multilabel_detection')['macro_f1']
        assert abs(off-score[i])<1e-10
        out[k]=dict(score=off,ci95=interval(u[:,i]),diff=float(score[j]-score[i]),diff_ci95=interval(u[:,j]-u[:,i]),
            empty=pred[k].count('-'),exact=int(sum(a==b for a,b in zip(pred[k],gold))),
            f1_per_label=(2*tp.sum(0)[i]/np.maximum(den.sum(0)[i],1)).tolist(),
            predictions_per_label=p[:,i].sum(0).astype(int).tolist(),true_per_label=truth.sum(0).astype(int).tolist())
    return out
def main():
    check(T/'locked.sha256');check(T/'inputs.sha256')
    values=jread(T/'blind.json');table=[];report={};fresh=[]
    for name,task in T4.items():
        rows=jread(D/(task+'.json'));assert len(rows)==200
        ref=reference(rows);det=name in DETECT
        # In Tier 4 the literal letter is the target. Audio references are placeholders, not written alternatives.
        correct=[]
        for e in ref:
            ids=parse_choice_set(e,multiple=det)
            assert ids is not None and (det or len(ids)==1) and ids<=set(LETTERS[:DETECT.get(name,4)].lower())
            correct.append(''.join(sorted(ids)).upper() or '-')
        pred={k:[values[name][r['id']]['pred'][k] for r in rows] for k in values[name][rows[0]['id']]['pred']}
        query=[x['paths'][-1] for x in rows]
        same=np.array([x['paths'][-1] in x['paths'][:-1] for x in rows])
        for j,x in enumerate(rows):
            table.append(dict(task=name,id=x['id'],query=Path(query[j]).stem,duplicate=int(same[j]),gold=correct[j],**{k:v[j] for k,v in pred.items()}))
        report[name]=dict(n=len(rows),unique_queries=len(set(query)),metric='macro_f1' if det else 'accuracy',published=TARGETS[name],duplicate_count=int(same.sum()))
        if det:
            result=detection_metrics(name,correct,pred,query)
        else:
            hit={k:np.array(v)==np.array(correct) for k,v in pred.items()}
            result=compare(hit,'soft',query)
            for k,v in pred.items():
                direct=accuracy([LETTERS.index(x) for x in v],[LETTERS.index(x) for x in correct])
                assert abs(direct-result[k]['score'])<1e-10
            if same.any():
                report[name]['excluding_duplicates']=compare({k:r[~same] for k,r in hit.items()},'soft',np.asarray(query)[~same])
        report[name]['scores']=result
        report[name]['binding_consistency']=float(np.mean(np.array(pred['soft'])==np.array(pred['rotated'])))
        report[name]['soft_vote_agreement']=float(np.mean(np.array(pred['soft'])==np.array(pred['vote'])))
        print(name,report[name]['metric'],'NatureLM',TARGETS[name],{k:round(r['score'],4) for k,r in result.items()})
        print('consistency',round(report[name]['binding_consistency'],3),'vs vote diff',np.round(result['vote']['diff_ci95'],4))
    save(T/'scores.json',report)
    csvout(T/'scored.csv',table)
if __name__=='__main__':main()
