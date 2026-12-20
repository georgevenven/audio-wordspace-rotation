"""Fetch only public, content-addressed audio absent from earlier panels."""
import json,sys,threading,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from hashlib import sha256
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parent
PRES=ROOT.parent.parent/'beans_presence'
sys.path.insert(0,str(ROOT.parent.parent/'beans_crow'))
from fetch import META,REV,URL,CACHE
TASKS=['bird-presence','amphibian-presence']
local=threading.local()

def official():
    f=CACHE/'metadata.parquet'
    assert sha256(f.read_bytes()).hexdigest()==META
    rows=pq.read_table(f,columns=['id','task','audio_paths'],filters=[('task','in',TASKS)]).to_pylist()
    assert len(rows)==3856
    return [{'id':r['id'],'task':r['task'],'path':r['audio_paths'][0]} for r in rows]
def original():
    return {r['path']:(panel,i) for panel,d in [('pilot',PRES),('transfer',PRES/'transfer')]
            for i,r in enumerate(json.loads((d/'manifest.json').read_text()))}
def fetch(full):
    p=ROOT/'cache'/Path(full).name
    if p.exists() and sha256(p.read_bytes()).hexdigest()==p.stem:return 0
    if not hasattr(local,'client'):
        local.client=requests.Session()
        local.client.mount('https://',HTTPAdapter(max_retries=Retry(total=4,backoff_factor=1,status_forcelist=(408,429,500,502,503,504))))
    r=local.client.get(URL+full,timeout=(20,85))
    r.raise_for_status()
    assert sha256(r.content).hexdigest()==p.stem
    temp=p.with_suffix('.part')
    temp.write_bytes(r.content);temp.replace(p)
    return len(r.content)

if __name__=='__main__':
    rows=official()
    files={r['path'] for r in rows}
    assert len(files)==3141
    known=original()
    assert set(known)<=files and len(known)==800
    to_fetch=sorted(files-set(known))
    (ROOT/'manifest.json').write_text(json.dumps(rows,indent=1)+'\n')
    (ROOT/'extra.json').write_text(json.dumps(to_fetch,indent=1)+'\n')
    print(len(rows),'rows',len(files),'files',len(to_fetch),'uncached',flush=True)
    total=0;bad=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs={pool.submit(fetch,r):r for r in to_fetch}
        for i,job in enumerate(as_completed(jobs),1):
            try:total+=job.result()
            except Exception as e:
                bad.append(jobs[job]);print('file issue',jobs[job],type(e).__name__,getattr(getattr(e,'response',None),'status_code',None),flush=True)
            if i%150==0 or i==len(jobs):print(i,'processed',total//1_000_000,'MB',len(bad),'issues',flush=True)
    (ROOT/'failed.json').write_text(json.dumps(bad))
    assert not bad, len(bad)
