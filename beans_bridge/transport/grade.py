"""Unit of uncertainty is the source recording of each query."""
from read import records,CODES
from method import F,R,CORE,SEEDS,EXTRA,total
from common import freeze,save,check,jread
from metrics import compare,csvout,boot_means,interval
from glimmer import soft
import numpy as np
from pathlib import Path


def tabulate(answers,audit,key):
    order=[(s,arm) for s in SEEDS for arm in CORE]+[(100,arm) for arm in EXTRA]
    out=[]
    for k,row in key.items():
        entry=dict(id=k,group=row['group'],fold=row['fold'],distractors=row['distractors'],truth=row['answer'])
        for s,arm in order:
            rec=answers[k,s,arm]
            stat=audit[f'{k}/{s}/{arm}']
            assert stat['sha']==rec['vectors_sha']
            name=arm if s==100 else arm+str(s)
            entry[name]=CODES.index(rec['top'])
            entry['nearest_'+name]=stat['nearest']
        for arm in CORE:
            v=np.mean([soft(answers[k,s,arm]['logits']) for s in SEEDS],axis=0)
            entry['mean_'+arm]=int(v.argmax())
        out.append(entry)
    return out


def summarize(rows):
    groups=[r['group'] for r in rows]
    target=np.array([r['truth'] for r in rows])
    original=np.array([r['nearest_center'] for r in rows])
    columns=[a if s==100 else a+str(s) for s in SEEDS for a in CORE]+list(EXTRA)
    p={name:np.array([r[name] for r in rows]) for name in columns+['mean_'+a for a in CORE]}
    near={name:np.array([r['nearest_'+name] for r in rows]) for name in columns}
    for s in SEEDS:
        suffix='' if s==100 else str(s)
        assert np.array_equal(near['center'+suffix],original)
        assert np.array_equal(near['span'+suffix],original)
        assert np.array_equal(near['ot_span'+suffix],near['ot_center'+suffix])
    accuracy={k:v==target for k,v in p.items()}
    common={k:v==original for k,v in p.items()}
    specific={k:p[k]==near[k] for k in near}
    output=dict(n=len(target),distinct_sources=len(set(groups)))
    for category,z in [('accuracy',accuracy),('original_cosine_agreement',common),('own_cosine_agreement',specific)]:
        r=compare(z,'span',groups)
        output[category]=r
        print(category,{k:round(v['score'],4) for k,v in r.items() if k in CORE+EXTRA or k.startswith('mean_')})
        output[category+'_ot']=compare({k:z[k] for k in CORE[:3]},'ot_span',groups)
        if z is not specific:
            pooled={'mean_'+k:z['mean_'+k] for k in CORE}
            output[category+'_mean']=compare(pooled,'mean_span',groups)
            output[category+'_ot_mean']=compare(pooled,'mean_ot_span',groups)
    output['cosine_accuracy']=compare({k:v==target for k,v in near.items()},'center',groups)
    output['cosine_retained']={k:float((v==original).mean()) for k,v in near.items()}
    return output


def main():
    for file in [F/'inputs.sha256',F/'answers.sha256',R/'trials.sha256',F/'transform.sha256']:
        check(file)
    data=records()
    assert len(data)==total()
    assert len(set(r['text_sha'] for r in data.values()))==1
    items=tabulate(data,jread(F/'stats.json'),jread(R/'truth.json'))
    report=summarize(items)
    csvout(F/'scored.csv',items)
    save(F/'scores.json',report)
    freeze(F/'scores.sha256',[F/'scores.json',F/'scored.csv',Path(__file__),F/'answers.sha256'])


if __name__=='__main__':
    main()
