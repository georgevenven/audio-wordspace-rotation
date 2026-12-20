"""Collect the disjoint remainder with no access to description text for feature extraction."""
import json, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from sample import META_PATH, TASK, pq, rank, fetch

def heldout():
    pool=pq.read_table(META_PATH,columns=['id','source_datasets','audio_paths','source_file_paths'],filters=[('task','=',TASK)]).to_pylist()
    used={r['path'] for f in ('manifest.json','behavior.json') for r in json.loads((ROOT.parent/f).read_text())}
    sources={v for r in pool if r['audio_paths'][0] in used for v in r['source_file_paths'] if v}
    data=[]
    for r in sorted(pool,key=lambda r:rank(r['id'])):
        clip,=r['audio_paths']
        if clip in used or sources.intersection(r['source_file_paths']):
            continue
        used.add(clip)
        sources.update(v for v in r['source_file_paths'] if v)
        data.append({'id':r['id'],'source':r['source_datasets'][0],'path':clip})
    assert len(data)==192 and sum(r['source']=='xeno-canto' for r in data)==96
    return data

def main():
    data=heldout()
    (ROOT/'manifest.json').write_text(json.dumps(data,indent=1)+'\n')
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs=[pool.submit(fetch,r) for r in data]
        from anchors import MODEL, SongMAEBackend, encode, load
        net=SongMAEBackend(model_source=MODEL,layers=(5,))
        features=[]
        for i,(r,f) in enumerate(zip(data,jobs)):
            f.result()
            y=load(ROOT.parent/'cache'/Path(r['path']).name)
            features.append(encode(net,y))
            if i%24==23:print(i+1,'clips verified and encoded',flush=True)
    np.savez(ROOT/'vectors.npz',ids=[r['id'] for r in data],
            **{k:np.stack([a[k] for a in features]) for k in ['neural','mel']})
if __name__=='__main__':main()
