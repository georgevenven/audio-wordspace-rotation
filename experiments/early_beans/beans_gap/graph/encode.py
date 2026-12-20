from pathlib import Path
from hashlib import sha256
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parent
FULL=ROOT.parent/'full'
sys.path.insert(0,str(ROOT.parent.parent/'beans_alignment'))
from anchors import load,encode,MODEL,REV,SongMAEBackend
def main():
    assert (Path.home()/'.cache/huggingface/hub/models--georgeven--songmae-base-32x1/refs/main').read_text().strip()==REV
    net=SongMAEBackend(model_source=MODEL,layers=(5,))
    assert net.frames==1000 and net.config.audio_sr==32000
    paths=json.loads((FULL/'extra.json').read_text())
    print(MODEL,REV,net.device,len(paths),flush=True)
    vectors=[]; digests=[]; padded=[]; silence=[]
    for j,name in enumerate(paths,1):
        p=FULL/'cache'/Path(name).name
        assert sha256(p.read_bytes()).hexdigest()==p.stem
        y=load(p)
        digests.append(sha256(y.tobytes()).hexdigest())
        silence.append(not np.any(y))
        if silence[-1]:y=np.zeros(16000,dtype=np.float32)
        elif len(y)<=2560:
            padded.append(j-1)
            y=np.pad(y,(0,3200-len(y)))
        vectors.append(encode(net,y))
        if j%200==0:print(j,'completed',flush=True)
    out={k:np.stack([q[k] for q in vectors]) for k in ['neural','mel']}
    assert all(np.isfinite(z).all() for z in out.values())
    np.savez(ROOT/'vectors.npz',paths=paths,audio_sha256=digests,padded=padded,silent=silence,**out)
    print('Done',len(paths),'short',len(padded),'silent',sum(silence),flush=True)
if __name__=='__main__':main()
