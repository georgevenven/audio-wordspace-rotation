from pathlib import Path
import sys,json
from concurrent.futures import ThreadPoolExecutor,as_completed
import pyarrow.parquet as pq
from hashlib import sha256
ROOT=Path(__file__).resolve().parent
FULL=ROOT.parent/'full'
sys.path.insert(0,str(FULL))
import download as dl
TASKS=['bird-presence','amphibian-presence','insect-presence','mammal-presence']
def main():
    p=dl.CACHE/'metadata.parquet'
    assert sha256(p.read_bytes()).hexdigest()==dl.META
    raw=pq.read_table(p,columns=['id','task','audio_paths'],filters=[('task','in',TASKS)]).to_pylist()
    rows=[dict(id=r['id'],task=r['task'],path=r['audio_paths'][0]) for r in raw]
    assert len(rows)==4940
    old={r['path'] for r in json.loads((FULL/'manifest.json').read_text())}
    paths=sorted({r['path'] for r in rows}-old)
    assert len(paths)==592
    (ROOT/'manifest.json').write_text(json.dumps(rows,indent=1)+'\n')
    (ROOT/'extra.json').write_text(json.dumps(paths,indent=1)+'\n')
    dl.ROOT=ROOT
    (ROOT/'cache').mkdir(exist_ok=True)
    size=0
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs=[pool.submit(dl.fetch,path) for path in paths]
        for i,j in enumerate(as_completed(jobs),1):
            size+=j.result()
            if i%100==0 or i==len(paths):print(i,'files',round(size/1e6),'MB',flush=True)
if __name__=='__main__':
    main()
