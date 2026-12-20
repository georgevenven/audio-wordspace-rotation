"""Take a deterministic, source-matched sample of the two released presence tasks."""
import json,sys
from hashlib import sha256
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from collections import Counter
import pyarrow.parquet as pq
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'beans_crow'))
from fetch import URL,META,REV
META_PATH=HERE.parent/'beans_crow/cache/metadata.parquet'
TASKS=('bird-presence','amphibian-presence')
SOURCES={'inaturalist':80,'xeno-canto':20}
def stable(namespace,key):
    return sha256(f'presence-1/{namespace}/{key}'.encode()).hexdigest()

def release():
    assert sha256(META_PATH.read_bytes()).hexdigest()==META
    return pq.read_table(META_PATH,filters=[('task','in',list(TASKS))]).to_pylist()

def choose():
    rows=release()
    prior={p.name for folder in ['beans_alignment','beans_crow','beans_tier4']
           for p in (HERE.parent/folder/'cache').glob('*.wav')}
    counts=Counter(r['audio_paths'][0] for r in rows)
    used,ids,names=set(),set(),set()
    sample=[]
    # Prioritize the rare source-outcome cells. Do not exclude all shared rows,
    # which would remove almost all iNaturalist amphibian negatives for birds.
    cells={}
    for r in rows:
        task=r['task']
        source,=r['source_datasets']
        label=r['messages'][1]['content']
        cells.setdefault((task,source,label),[]).append(r)
    assert len(cells)==8
    for (task,src,label),pool in sorted(cells.items(),key=lambda kv:(len(kv[1]),kv[0])):
        keep=[]
        for r in sorted(pool,key=lambda r:stable('choose',r['id'])):
            path,=r['audio_paths']
            rec,=r['source_audio_ids']
            fname,=r['source_file_paths']
            if path in used or rec in ids or fname in names or Path(path).name in prior:continue
            used.add(path); ids.add(rec); names.add(fname)
            keep.append(dict(id=r['id'],path=path,task=task,source=src))
            if len(keep)==SOURCES[src]:break
        assert len(keep)==SOURCES[src],(task,src,label,len(keep))
        sample.extend(keep)
    assert len(ids)==len(names)==len(used)==len(sample)==400
    return sorted(sample,key=lambda r:(TASKS.index(r['task']),stable('order',r['id'])))

def fetch(record):
    path=HERE/'cache'/Path(record['path']).name
    if path.is_file() and sha256(path.read_bytes()).hexdigest()==path.stem:
        return path.stat().st_size
    retry=Retry(total=4,backoff_factor=1,status_forcelist=[429,500,502,503,504])
    with requests.Session() as session:
        session.mount('https://',HTTPAdapter(max_retries=retry))
        result=session.get(URL+record['path'],timeout=(20,70))
        result.raise_for_status()
    assert sha256(result.content).hexdigest()==path.stem,path.name
    path.write_bytes(result.content)
    return len(result.content)

if __name__=='__main__':
    rows=choose()
    (HERE/'manifest.json').write_text(json.dumps(rows,indent=1)+'\n')
    print('Selected',len(rows),'at',REV,flush=True)
    total=0
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs={pool.submit(fetch,r):r['path'] for r in rows}
        for i,job in enumerate(as_completed(jobs),1):
            total+=job.result()
            if i%40==0:print(i,'verified',total//1_000_000,'MB',flush=True)
