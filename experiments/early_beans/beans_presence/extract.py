"""Reuse the prior synthetic anchors, SongMAE layer and direct feature extractor unchanged."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np
HERE=Path(__file__).resolve().parent
ALIGN=HERE.parent/'beans_alignment'
sys.path[:0]=[str(ALIGN),str(ALIGN/'paired')]
from anchors import encode,load,SongMAEBackend,MODEL,REV,KINDS,HZ
from measurements import describe
from prompts import profiles

def cards(rows,neural,mel,direct,silent):
    # The first 231 entries are the synthetic bank and synthetic validation only.
    reference=np.load(ALIGN/'vectors.npz')
    assert tuple(reference['kinds'])==tuple(KINDS) and list(reference['hz'])==HZ
    n=3*len(KINDS)*len(HZ)
    tags={}
    for label,array in [('neural',neural),('mel',mel)]:
        tags[label],audit=profiles(np.vstack([reference[label][:n],array]))
        assert audit==json.loads((ALIGN/'synthetic.json').read_text())[label]
    result=[]
    for i,r in enumerate(rows):
        values=dict(neural=tags['neural'][i],mel=tags['mel'][i],direct=' '.join(map(str,direct[i])))
        if silent[i]:values=dict.fromkeys(values,'digital silence')
        result.append(dict(id=r['id'],**values))
    return result

def main():
    rows=json.loads((HERE/'manifest.json').read_text())
    ref=Path.home()/'.cache/huggingface/hub/models--georgeven--songmae-base-32x1/refs/main'
    assert ref.read_text().strip()==REV
    net=SongMAEBackend(model_source=MODEL,layers=(5,))
    assert net.frames==1000 and net.config.audio_sr==32000
    print(MODEL,REV,net.device,flush=True)
    feats=[]; direct=[]; digests=[]; silent=[]
    for j,r in enumerate(rows,1):
        p=HERE/'cache'/Path(r['path']).name
        assert sha256(p.read_bytes()).hexdigest()==p.stem
        y=load(p)
        silent.append(not np.any(y))
        assert len(y)>2560 or silent[-1], (p,len(y))
        digests.append(sha256(y.tobytes()).hexdigest())
        if silent[-1]:
            # Padding permits computation at the 160 ms lag. Its features are
            # never displayed. All evidence types receive the same silence flag.
            y=np.zeros(16000,dtype=np.float32)
        feats.append(encode(net,y))
        direct.append(describe(y))
        if j%40==0:print(j,'encoded',flush=True)
    assert len(digests)==len(set(digests))==400
    arrays={k:np.stack([f[k] for f in feats]) for k in ('neural','mel')}
    arrays['direct']=np.array(direct)
    assert all(np.isfinite(a).all() for a in arrays.values())
    arrays['silent']=np.array(silent)
    np.savez(HERE/'vectors.npz',ids=[r['id'] for r in rows],audio_sha256=digests,**arrays)
    content=cards(rows,**arrays)
    (HERE/'cards.json').write_text(json.dumps(content,indent=1)+'\n')
    print('feature arrays',{k:v.shape for k,v in arrays.items()})
if __name__=='__main__':main()
