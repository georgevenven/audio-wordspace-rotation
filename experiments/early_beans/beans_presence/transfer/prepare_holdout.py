"""Select independently of audio or model predictions, using release strata and excluded species."""
from pathlib import Path
import sys,json
from concurrent.futures import ThreadPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import select_clips as base

def heldout():
    pool=base.release()
    by_id={r['id']:r for r in pool}
    seen=[by_id[r['id']] for r in json.loads((ROOT.parent/'manifest.json').read_text())]
    def species(r):return json.loads(r['metadata'])['species']
    excluded={species(r) for r in seen}
    used={r['audio_paths'][0] for r in seen}
    prior={p.name for folder in ('beans_crow','beans_tier4','beans_alignment')
           for p in (ROOT.parent.parent/folder/'cache').glob('*.wav')}
    groups={}
    for r in pool:
        if r['source_datasets']!=['inaturalist'] or species(r) in excluded or not species(r):continue
        if Path(r['audio_paths'][0]).name in prior:continue
        key=(r['task'],r['messages'][1]['content'])
        groups.setdefault(key,{}).setdefault(species(r),[]).append(r)
    out=[]
    for (task,answer),cand in sorted(groups.items(),key=lambda it:(len(it[1]),it[0])):
        n=0
        for name in sorted(cand,key=lambda k:base.stable('transfer/species/'+task,k)):
            options=[r for r in cand[name] if r['audio_paths'][0] not in used]
            if not options:continue
            r=min(options,key=lambda x:base.stable('transfer/select',x['id']))
            p=r['audio_paths'][0]
            used.add(p)
            out.append(dict(id=r['id'],path=p,task=task))
            n+=1
            if n==100:break
        assert n==100,(task,n)
    assert len(out)==len({r['path'] for r in out})==400
    assert len({by_id[r['id']]['source_audio_ids'][0] for r in out+json.loads((ROOT.parent/'manifest.json').read_text())})==800
    return sorted(out,key=lambda r:(r['task'],base.stable('transfer/order',r['id'])))

if __name__=='__main__':
    records=heldout()
    (ROOT/'manifest.json').write_text(json.dumps(records,indent=1)+'\n')
    base.HERE=ROOT
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs=[pool.submit(base.fetch,r) for r in records]
        total=0
        for i,f in enumerate(as_completed(jobs),1):
            total+=f.result()
            if i%40==0:print(i,'verified',total//1000000,'MB',flush=True)
