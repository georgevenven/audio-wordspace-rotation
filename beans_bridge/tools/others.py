"""Fetch the official torchaudio release and pinned BirdNET export. Retain integrity metadata locally."""
from pathlib import Path
import base64,hashlib,requests,json
from common import *
def public(uri,p,check,fn='sha256'):
    def digest(p):
        h=hashlib.new(fn)
        with open(p,'rb') as f:
            for b in iter(lambda:f.read(2**20),b''):h.update(b)
        return h.hexdigest()
    if not p.exists():
        with requests.get(uri,timeout=(10,90),stream=True) as r:
            r.raise_for_status()
            tmp=p.with_suffix('.part')
            with tmp.open('wb') as f:
                for chunk in r.iter_content(2**20):f.write(chunk)
            assert digest(tmp)==check
            tmp.replace(p)
    assert digest(p)==check
    print(p.name,hashlib.file_digest(p.open('rb'),'sha256').hexdigest(),flush=True)
def aves():
    for key,v in [('aves-base-all','hAF2yAsqhibj01/0DGrsqg=='),('birdaves-biox-large','ocvXlJvBHdtU0JdVPA11Zw==')]:
        url='https://storage.googleapis.com/esp-public-files/'+('birdaves/' if key.startswith('bird') else 'ported_aves/')+key+'.torchaudio.'
        public(url+'pt',ROOT/'models'/(key+'.pt'),base64.b64decode(v).hex(),'md5')
        c=requests.get(url+'model_config.json');c.raise_for_status()
        p=ROOT/'sources'/(key+'.json')
        if not p.exists():p.write_bytes(c.content)
        else:assert p.read_bytes()==c.content
def birdnet():
    sub='tphakala/BirdNET-v2.4';rev='c1c306dce2171b67c87b6442dd6f5f973da00c08'
    r=requests.get(f'https://huggingface.co/api/models/{sub}/revision/{rev}?blobs=true');r.raise_for_status()
    info=r.json();assert info['sha']==rev
    save(ROOT/'sources/birdnet_info.json',info)
    for f in info['siblings']:
        name=f['rfilename']
        if name=='BirdNET_v2.4_fp32.onnx':
            public(f'https://huggingface.co/{sub}/resolve/{rev}/{name}',ROOT/'models'/name,f['lfs']['sha256'])
        elif f.get('size',1e8)<1000000 and '/' not in name and ('label' in name.lower() or name in ['models.json','README.md','LICENSE']):
            a=requests.get(f'https://huggingface.co/{sub}/resolve/{rev}/{name}');a.raise_for_status()
            (ROOT/'sources'/('bn_'+name)).write_bytes(a.content)
            print('source',name)
if __name__=='__main__':aves();birdnet()
