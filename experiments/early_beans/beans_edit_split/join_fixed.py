"""Rejoin the pinned BEANS-Next metadata and verify all answers with its binary evaluator."""
from types import SimpleNamespace
from pathlib import Path
from hashlib import sha256
import sys
import csv
import json
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT.parent/'beans_tier4/official')]
from predict import verify, save, OLD_METHODS, read
from beans_next.metrics import score_sample

def readcsv(p):
    with p.open(newline='') as f:
        return list(csv.DictReader(f))

def main():
    for checks in ['locked.sha256','replies.sha256','blind.sha256']:
        verify(checks)
    meta=ROOT.parent/'beans_crow/cache/metadata.parquet'
    assert sha256(meta.read_bytes()).hexdigest()=='1ae8b0a890b71a0dcc8cb4b96806315aeaa50f5a9c04082ecdf21cfc53c1776f'
    rows=readcsv(ROOT/'blind.csv')
    assert len(rows)==len({r['path'] for r in rows})==480
    label={r['id']:r for r in pq.read_table(meta,filters=[('id','in',[r['id'] for r in rows])]).to_pylist()}
    old_p=ROOT.parent/'beans_probes/scored.csv'
    assert sha256(old_p.read_bytes()).hexdigest()==read('previous/origin.json')['scored.csv']
    old=readcsv(old_p)
    assert len(label)==len(old)==len(rows)
    n=0
    for q,h in zip(rows,old,strict=True):
        r=label[q['id']]
        assert q['id']==h['id'] and q['task']==r['task']==h['task']
        assert r['audio_paths']==[q['path']] and q['path']==h['path']
        assert r['source_datasets']==['inaturalist']
        y=r['messages'][1]['content'].strip()
        md=json.loads(r['metadata'])
        assert y in ('Yes','No') and str(int(y=='Yes'))==h['gold']
        for name in [k[:-7] for k in q if k.endswith('_rating')]:
            if name in OLD_METHODS:
                old_name={'perch_all':'perch_c','song_all':'song_c','direct':'direct'}[name]
                assert q[name]==h[old_name] and q[name+'_rating']==h[old_name+'_rating']
            ans={'1':'Yes','0':'No'}[q[name]]
            z=score_sample(SimpleNamespace(labels=y,metadata={}),post=SimpleNamespace(text=ans),
                           raw_predictions=[ans],task_type='presence_binary')
            assert z['top1_accuracy']==int(ans==y)
            n+=1
        q.update(gold=int(y=='Yes'),species=md['species'],taxon=md['class'],source='inaturalist')
    assert n==5280
    save('scored.csv',rows)
    print('Official checks',n,'of which',8*480,'are new. Prior IDs, ratings and labels all match.')
if __name__=='__main__':
    main()
