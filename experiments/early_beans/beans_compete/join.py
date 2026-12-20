"""Verify unaltered responses and reselect the panel against the pinned release."""
from pathlib import Path
from collections import Counter
import csv
import sys
import json
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from predict import check,read,writecsv
from select_panel import select,RELEASE,TASKS,CLASSES

def main():
    for k in ['selection','locked','replies','blind']:
        check(k+'.sha256')
    panel,cells=select()
    assert cells==read('strata.json')
    assert [q['path'] for q in panel]==read('manifest.json')
    with (ROOT/'blind.csv').open() as f:
        decisions=list(csv.DictReader(f))
    lookup={q['path']:q for q in panel}
    old={r['path'] for r in json.loads((ROOT.parent/'beans_probes/facts.json').read_text())}
    assert not old&lookup.keys()
    release=pq.read_table(RELEASE,filters=[('task','in',TASKS)]).to_pylist()
    linked={}
    oldids=set()
    for r in release:
        p=r['audio_paths'][0]
        if p in old or p in lookup:
            ids=[r['source_audio_ids'][0],r['source_file_paths'][0]]
            if p in old:
                oldids.update(ids)
                continue
            meta=json.loads(r['metadata'])
            assert meta['species']==lookup[p]['species'] and meta['class']==lookup[p]['taxon']
            assert r['source_datasets']==['inaturalist']
            assert (r['messages'][1]['content'].strip()=='Yes')==(r['task']==TASKS[1+CLASSES.index(meta['class'])])
            for key in ids:
                assert linked.setdefault(key,p)==p
    assert oldids.isdisjoint(linked) and set(linked.values())==lookup.keys()
    rows=[]
    for q,ans in zip(panel,decisions,strict=True):
        assert q['path']==ans['path']
        rows.append(dict(**ans,gold=CLASSES.index(q['taxon'])+1,**{k:v for k,v in q.items() if k!='path'}))
    assert Counter(q['gold'] for q in rows)=={1:90,2:90,3:90}
    writecsv('scored.csv',rows)
    print('Checked',len(rows),'distinct recordings and',len({r['species'] for r in rows}),'species. No shared recording, observation or sound ID with the earlier 608.')
if __name__=='__main__':
    main()
