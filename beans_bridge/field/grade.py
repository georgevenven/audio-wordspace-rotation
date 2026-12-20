"""Verify every prediction, open the two sealed detection tasks only, then audit overlap and labels."""
from evaluator import *
from choices import answers
from pulses import MAPPING
import pyarrow.parquet as pq
import csv
import hashlib


def decisions(name):
    dest=FIELD/('pulse-jobs' if name=='gibbon' else 'dcase-jobs')
    responses={k:r['top'] for k,r in answers(dest).items()}
    info=fileset(name)
    out={}
    if name=='gibbon':
        direct=jread(FIELD/'pulse-direct.json')
        for key,paths in direct.items():
            record={m+'_'+k:ids for m,v in paths.items() for k,ids in v.items()}
            for mode,label in [('measured','neural_lm'),('wave','wave_lm')]:
                job=mode+'-'+key
                assert bool(paths[mode]['rule'])==(job in responses)
                record[label]=MAPPING[responses.get(job,'A')]
            record['prior']=MAPPING[responses['prior']]
            out[key]=record
    else:
        direct=jread(FIELD/'dcase-direct.json')
        for key,row in direct.items():
            record=row['decisions'].copy()
            assert bool(row['mapping'])==(key in responses)
            picked=row['mapping'][responses[key]] if row['mapping'] else -1
            record['named_lm']=[picked] if picked>=0 else []
            out[key]=record
    assert info.keys()==out.keys()
    legal=[i for i,s in enumerate(LABELS[name]) if s!='None']
    for item in out.values():
        item.update(none=[],always_all=legal)
        assert all(set(val)<=set(legal) for val in item.values())
    return out,dest


def lock():
    deps=[FIELD/'grade.py',FIELD/'evaluator.py',FIELD/'eval-requirements.txt',ROOT/'docs/field-metric.md']
    predictions={}
    for name in SETS:
        predictions[name],folder=decisions(name)
        deps.extend([folder/'inputs.sha256',folder/'answers.sha256'])
        print(name,len(predictions[name]),'rows,',len(next(iter(predictions[name].values()))),'methods')
    p=FIELD/'decisions.json';save(p,predictions,True)
    freeze(FIELD/'locked.sha256',[p,*deps])
    return predictions


def keys():
    check(FIELD/'locked.sha256');check(Z/'release.sha256')
    ids={k for g in SETS for k in fileset(g)}
    key={}
    for j,entry in enumerate(jread(Z/'origin.json')['shards']):
        f=SUBSET/str(j)/'labels.parquet'
        with f.open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==entry['sealed']
        wanted=[v['key'] for v in jread(f.parent/'view.json')['rows'] if v['key'] in ids]
        rows=pq.read_table(f,filters=[('key','in',wanted)]).to_pylist()
        assert len(rows)==len(wanted)
        for row in rows:
            k=row['key']
            assert k in ids and k not in key
            key[k]=row['output']
    assert key.keys()==ids
    return key


def summary(pred,y,mask):
    if len(y)==0:return dict(n=0)
    p=pred.any(1).astype(int)
    hit=per_class(pred,y)
    return dict(n=len(pred),named_f1=float(hit[mask].mean()),all_labels=float(hit.mean()),
        by_class=hit.tolist(),true_counts=y.sum(0).tolist(),guessed_counts=pred.sum(0).tolist(),
        tp=(pred*y).sum(0).tolist(),any_f1=float(per_class(p,y.any(1).astype(int))),
        predicted_any=int(p.sum()),actual_any=int(y.any(1).sum()),exact=float(np.mean(np.all(pred==y,axis=1))))


def resample(x,y,groups,n=3000):
    clusters,inv,counts=np.unique(groups,return_inverse=True,return_counts=True)
    m=len(clusters)
    if m<10 or max(counts)>.4*len(y):return None
    # A connected component is the unit of resampling. Preserve every row and type inside a component.
    values=np.concatenate([2*x*y,x+y],axis=1)
    totals=np.zeros((m,values.shape[1]))
    np.add.at(totals,inv,values)
    rng=np.random.default_rng(51110)
    sampled=[]
    for start in range(0,n,100):
        freq=rng.multinomial(m,np.full(m,1/m),size=(min(100,n-start),))
        a,b=np.split(freq@totals,2,axis=1)
        sampled.append((a/np.maximum(1,b)).mean(1))
    return np.concatenate(sampled)


def analyze(name,records,truth):
    check(J/(name+'.sha256'))
    overlap=jread(J/(name+'.json'))['queries']
    ids=sorted(records);texts=[truth[k] for k in ids]
    group=np.array([overlap[k]['component'] for k in ids])
    y=table(name,texts)
    mask=y.any(0)
    schemes={f'without_{condition}':np.array([not overlap[k][condition] for k in ids])
              for condition in ['matched','adjacent','related']}
    report={};table_rows={}
    names=list(records[ids[0]])
    draws={}
    primary='neural_lm' if name=='gibbon' else 'named_lm'
    for method in names:
        p=np.zeros_like(y)
        for i,k in enumerate(ids):p[i,records[k][method]]=1
        value,effective=verify(name,p,y,texts)
        result=summary(effective,y,mask)
        assert abs(result['named_f1']-value)<1.e-10
        result['score']=value
        result['raw']=summary(p,y,mask)
        result['postprocess_changes']=int(np.any(p!=effective,axis=1).sum())
        for key,flags in schemes.items():result[key]=summary(effective[flags],y[flags],mask)
        if name=='dcase':
            mammal=np.isin(np.arange(len(mask)),[4,8,9,14,15])
            bird=~mammal & (np.arange(len(mask))!=11)
            for family,which in [('bird',bird),('mammal',mammal)]:
                result[family]=float(per_class(effective,y)[which&mask].mean())
        draws[method]=resample(effective[:,mask],y[:,mask],group)
        if draws[method] is not None:result['ci95']=np.quantile(draws[method],[.025,.975]).tolist()
        report[method]=result
        table_rows[method]=[outcome(name,r) for r in p]
        unknown=result['without_adjacent'].get('named_f1',-1)
        print(name,method,'official',round(value,5),'any',round(result['any_f1'],4),
            'outside adjacent',round(unknown,4),'reparsed',result['postprocess_changes'],flush=True)
    if draws[primary] is not None:
        for method,row in report.items():
            row['primary_minus_ci95']=np.quantile(draws[primary]-draws[method],[.025,.975]).tolist()
    with (FIELD/(name+'.csv')).open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['key','component','overlap','adjacent','same_component','truth',*names])
        for i,k in enumerate(ids):
            writer.writerow([k,group[i],*[int(overlap[k][a]) for a in ('matched','adjacent','related')],
                             texts[i],*[table_rows[m][i] for m in names]])
    return dict(n=len(ids),components=len(set(group)),largest=max(Counter(group).values()),
          labels=LABELS[name],included=mask.tolist(),primary=primary,scores=report)


def main():
    test()
    sealed=lock();gold=keys()
    results={k:analyze(k,rows,gold) for k,rows in sealed.items()}
    save(FIELD/'scores.json',results)
    freeze(FIELD/'scores.sha256',[FIELD/'locked.sha256',FIELD/'scores.json',
           *[FIELD/(k+'.csv') for k in SETS],*[J/(k+'.sha256') for k in SETS]])


if __name__=='__main__':main()
