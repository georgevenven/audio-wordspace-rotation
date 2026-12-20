"""Open the answer key only after all model decisions are saved. Use the official evaluator."""
from pathlib import Path
from hashlib import sha256
from types import SimpleNamespace
import json,csv,sys
import numpy as np
from scipy.stats import rankdata
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
sys.path[:0]=[str(ROOT),str(BASE/'beans_tier4/official')]
from predict import TASKS,read,check_hash,GAP
from beans_next.metrics import score_sample
def csvread(p):
    with p.open() as f:return list(csv.DictReader(f))
def stats(selected,k):
    q=[r for r in selected if r.get(k,'')!='']
    if not q:return None
    gc=np.array([r['gold'] for r in q],bool)
    a=np.array([int(r[k]) for r in q],bool)
    p=int(gc.sum());m=len(q)-p
    au=None
    if p and m and k+'_score' in q[0]:
        v=np.array([float(r[k+'_score']) for r in q])
        au=float((rankdata(v)[gc].sum()-p*(p+1)/2)/(p*m))
    tp=int((gc&a).sum());tn=int((~gc&~a).sum())
    return dict(n=len(q),pos=p,hits=tp+tn,accuracy=(tp+tn)/len(q),tp=tp,tn=tn,
                sensitivity=tp/p if p else None,specificity=tn/m if m else None,auc=au)
def report(rows,methods):
    results={}
    for k in methods:
        parts=[stats([r for r in rows if r['task']==t],k) for t in TASKS]
        vals=[s for s in parts if s]
        if not vals:continue
        results[k]=dict(macro=float(np.mean([s['accuracy'] for s in vals])),tasks=dict(zip(TASKS,parts)))
    return dict(n=len(rows),files=len({q['path'] for q in rows}),species=len({q['species'] for q in rows}),methods=results)
def main():
    check_hash('locked.sha256');check_hash('blind.sha256');check_hash('responses.sha256')
    meta=BASE/'beans_crow/cache/metadata.parquet'
    assert sha256(meta.read_bytes()).hexdigest()=='1ae8b0a890b71a0dcc8cb4b96806315aeaa50f5a9c04082ecdf21cfc53c1776f'
    key={r['id']:r for r in pq.read_table(meta,filters=[('task','in',TASKS)]).to_pylist()}
    rows=csvread(ROOT/'blind.csv')
    assert len(rows)==len(key)==4940 and {r['id'] for r in rows}==set(key)
    methods=[k for k in list(rows[0])[5:] if not k.endswith('_score')]
    old={r['id']:int(r['prior']) for r in csvread(GAP/'four/scored.csv')}
    oldaxis={r['id']:r['axis'] for r in read(GAP/'graph/axis_blind.json')}
    oldgraph={r['id']:r['graph'] for r in read(GAP/'graph/axis_blind.json')}
    record=0
    for r in rows:
        q=key[r['id']]
        assert q['task']==r['task'] and q['audio_paths']==[r['path']]
        label=q['messages'][1]['content'].strip()
        assert label in ['Yes','No']
        r.update(gold=int(label=='Yes'),species=json.loads(q['metadata'])['species'],bio_class=json.loads(q['metadata'])['class'],
                 source=q['source_datasets'][0],species_head=old[r['id']],old_axis=oldaxis.get(r['id'],''),old_graph=oldgraph.get(r['id'],''))
        # Check every binary method against the official metric, reusing the two possible answers.
        official=[]
        for ans in ['No','Yes']:
            off=score_sample(SimpleNamespace(labels=label,metadata={}),post=SimpleNamespace(text=ans),raw_predictions=[ans],task_type='presence_binary')
            official.append(off['top1_accuracy'])
        for k in methods:
            if r[k]=='':continue
            assert r[k] in ('0','1') and official[int(r[k])]==int(int(r[k])==r['gold'])
            record+=1
    print('checked',record,'binary scores')
    shown={r['path'] for r in rows if int(r['shown'])}
    species={r['species'] for r in rows if int(r['shown'])}
    assert len(shown)==159
    rest=[r for r in rows if not int(r['shown'])]
    sets={'unshown':rest,'all':rows,'novel_species':[r for r in rest if r['species'] not in species],
          'earlier_graph':[r for r in rest if r['old_axis']!=''],
          'inat':[r for r in rest if r['source']=='inaturalist'],'xc':[r for r in rest if r['source']=='xeno-canto']}
    out={}
    for cohort,selected in sets.items():
        v=report(selected,methods+['species_head']+(['old_axis','old_graph'] if cohort=='earlier_graph' else []))
        out[cohort]=v
        print(cohort,v['n'],v['files'],v['species'])
        for k,r in v['methods'].items():
            if cohort!='unshown' and k not in ['perch_group','perch_single','song_group','song_single','old_graph','old_axis','species_head','perch_group_rank','perch_single_rank']:continue
            print(f"{k:24s}",' '.join(f"{s['accuracy']*100:5.2f}" if s else '  -  ' for s in r['tasks'].values()),'mean',round(100*r['macro'],2))
    (ROOT/'summary.json').write_text(json.dumps(out,indent=1)+'\n')
    with (ROOT/'scored.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
