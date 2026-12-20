"""Only after locking the two-decile scores, join their original question labels."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import csv
import json
import sys
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from predict import read,save,verify
from analyze import TASKS
from types import SimpleNamespace
sys.path.insert(0,str(ROOT.parent/'beans_tier4/official'))
from beans_next.metrics import score_sample

def main():
    verify('transfer_plan.sha256')
    verify('transfer_blind.sha256')
    meta=ROOT.parent/'beans_crow/cache/metadata.parquet'
    assert sha256(meta.read_bytes()).hexdigest()=='1ae8b0a890b71a0dcc8cb4b96806315aeaa50f5a9c04082ecdf21cfc53c1776f'
    q=pq.read_table(meta,filters=[('task','in',TASKS)]).to_pylist()
    prior=set(r['path'] for r in read('evidence.json'))|set(json.loads((ROOT.parent/'beans_probes/reference.json').read_text()))
    assert len(prior)==608
    earlier={json.loads(r['metadata'])['species'] for r in q if r['audio_paths'][0] in prior}
    earlier_ids={r['source_audio_ids'][0] for r in q if r['audio_paths'][0] in prior}
    earlier_paths={r['source_file_paths'][0] for r in q if r['audio_paths'][0] in prior}
    with (ROOT/'transfer_blind.csv').open() as f:
        features={r['path']:r for r in csv.DictReader(f)}
    assert not set(features)&prior and len(features)==read('transfer_selection.json')['new']
    tax=defaultdict(set)
    seen=defaultdict(set)
    sources=defaultdict(set)
    out=[]
    for r in q:
        p=r['audio_paths'][0]
        if p not in features:
            continue
        assert r['source_audio_ids'][0] not in earlier_ids and r['source_file_paths'][0] not in earlier_paths
        item=features[p]
        md=json.loads(r['metadata'])
        t=r['task']
        ref=r['messages'][1]['content'].strip()
        assert ref in ('Yes','No')
        assert (ref=='Yes')==(md['class']==['Aves','Amphibia','Insecta','Mammalia'][TASKS.index(t)])
        tax[p].add(md['class'])
        seen[p].add(md['species'])
        sources[p].add(r['source_datasets'][0])
        a=dict(id=r['id'],path=p,task=t,gold=int(ref=='Yes'),species=md['species'],taxon=md['class'],source=r['source_datasets'][0])
        for enc in ['perch','song','mel']:
            guess=(int(item[enc+'_bird'])==1)==(t=='bird-presence')
            s='Yes' if guess else 'No'
            score=score_sample(SimpleNamespace(labels=ref,metadata={}),post=SimpleNamespace(text=s),
                               raw_predictions=[s],task_type='presence_binary')
            assert score['top1_accuracy']==int(s==ref)
            a[enc]=int(guess)
        out.append(a)
    assert set(features)==set(tax)
    files=[]
    for p in features:
        # If the release gives a waveform conflicting focal taxa, skip it for the unique-file view.
        if len(tax[p])!=1 or len(sources[p])!=1:
            continue
        files.append(dict(path=p,species=' | '.join(sorted(seen[p])),taxon=next(iter(tax[p])),
                          source=next(iter(sources[p])),unseen_species=int(seen[p].isdisjoint(earlier))))
    print(len(out),'questions',len(files),'unique files with one taxon,',len(features)-len(files),'ambiguous')
    print('Species absent from earlier 608:',sum(r['unseen_species'] for r in files),'files')
    save('transfer_files.csv',files)
    save('transfer_questions.csv',out)
if __name__=='__main__':
    main()
