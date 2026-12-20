"""Score frozen decisions with official accuracy. Does the threshold work on the two other tasks?"""
from pathlib import Path
from types import SimpleNamespace
import json,csv,sys
from hashlib import sha256
import numpy as np
from scipy.stats import rankdata
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent.parent
sys.path.insert(0,str(ROOT.parent/'full'))
from evaluate import csvread,stats,score_sample
T2={'bird-presence':91.5,'amphibian-presence':96.4,'insect-presence':93.4,'mammal-presence':87.9}
def report(r):
    pos=np.array([x['gold']==1 for x in r])
    n=len(r);p=int(pos.sum())
    auc=float((rankdata([x['score'] for x in r])[pos].sum()-p*(p+1)/2)/(p*(n-p))) if n>p>0 else None
    return dict(n=n,positive=p,auroc=auc,scores={k:stats(r,k) for k in ('prior','rank','top')})
def main():
    for l in (ROOT/'blind.sha256').read_text().splitlines():
        h,p=l.split('  ',1);assert sha256((ROOT/p).read_bytes()).hexdigest()==h
    md=BASE/'beans_crow/cache/metadata.parquet'
    assert sha256(md.read_bytes()).hexdigest()=='1ae8b0a890b71a0dcc8cb4b96806315aeaa50f5a9c04082ecdf21cfc53c1776f'
    key={r['id']:r for r in pq.read_table(md,filters=[('task','in',list(T2))]).to_pylist()}
    rows=csvread(ROOT/'blind.csv')
    assert len(key)==len(rows)==4940 and {r['id'] for r in rows}==set(key)
    date={q['id']:q['observed_upload'] for q in csvread(ROOT.parent/'full/scored.csv')}
    for r in rows:
        m=key[r['id']]
        assert m['task']==r['task'] and m['audio_paths']==[r['path']]
        label=m['messages'][1]['content'].strip()
        assert label in {'Yes','No'}
        r.update(gold=int(label=='Yes'),score=float(r['score']),source=m['source_datasets'][0])
        for k in ['prior','rank','top']:
            r[k]=int(r[k])
            ans=('No','Yes')[r[k]]
            off=score_sample(SimpleNamespace(labels=label,metadata={}),post=SimpleNamespace(text=ans),raw_predictions=[ans],task_type='presence_binary')
            assert off['top1_accuracy']==(r[k]==r['gold'])
    results={}
    for t,reference in T2.items():
        group=[r for r in rows if r['task']==t]
        main=report(group)
        assert main['positive']*2==len(group)
        sets={'all':main}
        if t in ('bird-presence','amphibian-presence'):
            sets['fresh']=report([r for r in group if r['panel']=='fresh'])
            sets['post_snapshot']=report([r for r in group if date[r['id']]>='2025-04-01'])
        else:
            sets['additional']=report([r for r in group if r['panel']=='additional'])
        for z in {r['source'] for r in group}:sets[z]=report([r for r in group if r['source']==z])
        results[t]=dict(t2_percent=reference,**sets)
        print(t,'n',main['n'],'cutoff',round(float(group[0]['cutoff']),5),'auc',round(main['auroc'],4),
              {k:round(100*r['accuracy'],2) for k,r in main['scores'].items()},'T2',reference)
        print('sensitivity and specificity',main['scores']['prior'])
    (ROOT/'summary.json').write_text(json.dumps(results,indent=1)+'\n')
    with (ROOT/'scored.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
