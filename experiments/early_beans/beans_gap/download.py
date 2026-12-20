"""Fetch the versioned Perch ONNX release, verify file digests, and cache the public taxonomy."""
from pathlib import Path
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
ROOT=Path(__file__).resolve().parent/'perch'
PIN='bb0f724ee99fa4e0dc3637d8bbdc6a0e26660480'
HOPLITE='75fd8a4a3cd4c33c4ccd34ddbf748d8c0027184e'
MODEL=f'https://huggingface.co/Calotriton/perch-v2-onnx/resolve/{PIN}/'
TAX=f'https://raw.githubusercontent.com/google-research/perch-hoplite/{HOPLITE}/perch_hoplite/taxonomy/'
checks={'perch_v2.onnx':'bf0c8467a924cb074663970ca4a0ab1e143602121930209657d0dff5d5cefa1f',
        'labels.csv':'e4d5c0397d8fb08bf90c6b13a34810af53504faad927e472fcc567793c9de057',
        'perch_v2_ebird_classes.csv':'861aef71b679d8dcf07c0c71375188c46b680bd808c61a539f254dc21319bcc9'}
def fetch(name):
    p=ROOT/name
    if p.exists() and name in checks and sha256(p.read_bytes()).hexdigest()==checks[name]:return
    base=TAX if name.endswith('.sqlite') else MODEL
    with requests.Session() as client:
        client.mount('https://',HTTPAdapter(max_retries=Retry(total=3,backoff_factor=1,status_forcelist=(429,500,502,503,504))))
        with client.get(base+name,stream=True,timeout=(20,75)) as r:
            r.raise_for_status()
            dig=sha256()
            with p.with_suffix('.tmp').open('wb') as f:
                for block in r.iter_content(1024*1024):
                    f.write(block);dig.update(block)
    if name in checks:assert dig.hexdigest()==checks[name]
    p.with_suffix('.tmp').replace(p)
    print(name,dig.hexdigest(),p.stat().st_size,flush=True)
if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(fetch,['taxonomy_database.sqlite',*checks]))
