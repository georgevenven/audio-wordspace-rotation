"""Pin the off-the-shelf AudioSet classifier used for ESC-50. No custom model code."""
from common import *
import requests
import time

REV='f826b80d28226b62986cc218e5cec390b1096902'
PREFIX='https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593/resolve/'+REV+'/'
MODEL=ROOT/'models/ast'
FILES={'config.json':(26763,'9b822c630bc1a61312ac702cca4d8fb5a524e729'),
       'preprocessor_config.json':(297,'d93e9e561c374604096fd5868c97e08130638f72'),
       'model.safetensors':(346404948,'ae0c1e2ad4e1381d851fa9bf298ba13ebc9c5a914cdee2dbe427a6583869924d')}


def verify(p,name):
    size,expected=FILES[name]
    assert p.stat().st_size==size
    if len(expected)==64:
        assert hashfile(p)==expected
    else:
        assert hashlib.sha1(f'blob {size}\0'.encode()+p.read_bytes()).hexdigest()==expected


def download():
    MODEL.mkdir(exist_ok=True)
    for name in FILES:
        p=MODEL/name
        if not p.exists():
            temp=p.with_suffix('.part')
            for k in range(4):
                try:
                    with requests.get(PREFIX+name,stream=True,timeout=(12,90),params={'download':'true','request':k}) as r:
                        r.raise_for_status()
                        with temp.open('wb') as out:
                            for chunk in r.iter_content(1024*1024):
                                out.write(chunk)
                    verify(temp,name)
                    temp.replace(p)
                    break
                except (AssertionError,requests.exceptions.RequestException) as error:
                    print(type(error).__name__,'attempt',k+1,flush=True)
                    if k==3:raise
                    time.sleep(3)
        verify(p,name)
        print(name,p.stat().st_size,'verified',hashfile(p)[:12],flush=True)


if __name__=='__main__':
    download()
