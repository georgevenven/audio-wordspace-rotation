"""Add a disjoint 3-way Tier 2 behavior sample before any models are queried."""
from pathlib import Path
import sys, json, re
import numpy as np
from concurrent.futures import ThreadPoolExecutor
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from sample import rank, fetch, rows, META_PATH, pq

def sample_behavior():
    pool=pq.read_table(META_PATH,filters=[('task','=','t2-behavior')]).to_pylist()
    # Exclude the entire description split, including unused clips, by path and source file.
    used={r['audio_paths'][0] for r in rows()}
    names={v for r in rows() for v in r['source_file_paths'] if v}
    keep=[]
    for source in ['inaturalist','xeno-canto']:
        group=[]
        for r in sorted(pool,key=lambda r:rank(r['id'])):
            q=r['messages'][0]['content'].replace('<Audio><AudioHere></Audio>','').strip()
            path,=r['audio_paths']
            if r['source_datasets']!=[source] or path in used or names.intersection(r['source_file_paths']):
                continue
            if re.findall(r'\b([a-fA-F])\)',q)!=list('abc'):
                continue
            used.add(path)
            names.update(v for v in r['source_file_paths'] if v)
            group.append(dict(id=r['id'],path=path,source=source,options=q.replace('\nOptions: ',' ')))
            if len(group)==24:break
        assert len(group)==24
        keep+=group
    return sorted(keep,key=lambda r:rank('order'+r['id']))

if __name__=='__main__':
    data=sample_behavior()
    (ROOT/'behavior.json').write_text(json.dumps(data,indent=1)+'\n')
    with ThreadPoolExecutor(max_workers=6) as pool:
        print(sum(pool.map(fetch,data)),'bytes verified',flush=True)
    from anchors import MODEL, SongMAEBackend, encode, load
    model=SongMAEBackend(model_source=MODEL,layers=(5,))
    feats=[encode(model,load(ROOT/'cache'/Path(r['path']).name)) for r in data]
    np.savez(ROOT/'behavior.npz',ids=[r['id'] for r in data],
             **{k:np.stack([a[k] for a in feats]) for k in ['neural','mel']})
    print(len(data),'encoded')
