"""Fetch only the requested official, pinned, SHA-256 verified local text weights."""
import requests,hashlib,sys,time,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
meta=json.loads((root/'sources/model.json').read_text())
assert meta['sha']=='916bf4e6737f6e99751310a7d4c569f21da516aa'
checks={'Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf':'ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91','mmproj-Muse-Glimmer-1.5-30B-INT4.gguf':'7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827'}
for name in sys.argv[1:] or [next(iter(checks))]:
    dest=root/'models'/name
    info=next(x for x in meta['siblings'] if x['rfilename']==name)
    assert info['lfs']['sha256']==checks[name]
    url=f"https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/{meta['sha']}/{name}"
    tmp=dest if dest.exists() else dest.with_suffix('.part')
    for n in range(12):
        start=tmp.stat().st_size if tmp.exists() else 0
        if start==info['size']:break
        assert tmp!=dest and start<info['size']
        try:
            with requests.get(url,stream=True,timeout=(12,120),headers={'Range':f'bytes={start}-'} if start else {}) as r:
                r.raise_for_status()
                if start:assert (r.status_code==206 and r.headers.get('content-range','').startswith(f'bytes {start}-'))
                with tmp.open('ab') as out:
                    for i,chunk in enumerate(r.iter_content(4*1024**2)):
                        out.write(chunk)
                        if not i%100:print(round(out.tell()/info['size']*100,1),'%',time.strftime('%T'),flush=True)
        except Exception as error:print(type(error).__name__,n);time.sleep(min(20,2**n))
    with tmp.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==checks[name]
    tmp.replace(dest);print('Verified',dest)
