"""Local cache for public benchmark audio. No reference answers are extracted."""
from common import *
from concurrent.futures import ThreadPoolExecutor
import requests,time,random,threading,sys
T1=['t1-snr-mcq','t1-snr-regression','f0-mean-heldout-taxa','f0-mean-seen-taxa']
OTHER=['t3-species-count-oe','t3-vocalization-count-total-oe','t3-vocalization-count-per-species-oe','t3-vocalization-cooccurrence-binary','t3-frequency-range-description','t3-vocalization-referring-mcq','t3-vocalization-count-total-mcq']
STATE=threading.local()
STOP=threading.Event()
def get(p):
    if STOP.is_set():return 'deferred',0
    old=locate(p,False)
    name=Path(p).name
    if old and hashfile(old)==Path(p).stem:return 'cached',old.stat().st_size
    assert p.startswith('audio/') and name.endswith('.wav') and len(name)==68
    out=ROOT/'cache/audio'/name
    if not hasattr(STATE,'session'):STATE.session=requests.Session()
    for attempt in range(6):
        try:
            r=STATE.session.get(URL+p,timeout=(12,70))
            if r.status_code==429:
                time.sleep(min(335,int(r.headers.get('Retry-After','180'))+3))
                continue
            r.raise_for_status()
            if H(r.content)!=out.stem: raise ValueError('checksum')
            tmp=out.with_suffix('.part')
            tmp.write_bytes(r.content)
            tmp.replace(out)
            time.sleep(.25)
            return 'fetched',out.stat().st_size
        except Exception as e:
            er=type(e).__name__
            if attempt<5:time.sleep(1.8**attempt)
    return er,0

def main():
    samples=questions()
    order=sys.argv[1:] or [*T3,'t3-vocalization-cooccurrence-binary',*T1,*OTHER]
    save(D/'inventory.json',{k:dict(rows=len(v),clips=len({p for r in v for p in r['paths']})) for k,v in samples.items()})
    seen=set()
    for task in dict.fromkeys(order):
        if task not in samples:
            print('Missing metadata task',task);continue
        rows=samples[task]
        dest=D/(task+'.json')
        if dest.exists():assert jread(dest)==rows
        else:save(dest,rows,True)
        files=sorted({p for r in rows for p in r['paths']}-seen)
        states=Counter()
        elapsed=time.time()
        sizes=0
        errors=[]
        with ThreadPoolExecutor(max_workers=4) as pool:
            for i,(name,result) in enumerate(zip(files,pool.map(get,files)),1):
                state,size=result
                states[state]+=1;sizes+=size
                if not size:
                    errors.append(name)
                    if len(errors)>12:STOP.set()
                if i%150==0 or i==len(files):
                    print(task,i,'/',len(files),dict(states),round(sizes/1e6,2),'MB',round(time.time()-elapsed,1),'s',flush=True)
        if errors:save(D/('missing_'+task+'.json'),errors)
        if STOP.is_set():raise RuntimeError(task)
        seen.update(files)
    print('Finished',len(seen),'unique paths.')
if __name__=='__main__':main()
