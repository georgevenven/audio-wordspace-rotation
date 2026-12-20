"""Frozen Perch embeddings only. No species outputs requested from the graph."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'beans_gap'))
from perch_run import MODEL,windows,ort
def net():
    assert sha256(MODEL.read_bytes()).hexdigest()=='bf0c8467a924cb074663970ca4a0ab1e143602121930209657d0dff5d5cefa1f'
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
    opts.add_session_config_entry('session.intra_op.allow_spinning','0')
    return ort.InferenceSession(str(MODEL),sess_options=opts,providers=['CPUExecutionProvider'])
def main():
    session=net()
    files=sorted((ROOT/'audio').glob('*.npz'))
    def run(f):
        out=ROOT/'outputs'/('p'+f.name)
        if out.exists():return
        with np.load(f) as z:
            x=np.stack([windows(y)[0] for y in z['audio']]).astype(np.float32)
            digest=z['digest']
        v=session.run(['embedding'],{'inputs':x})[0]
        assert v.shape==(len(x),1536) and np.isfinite(v).all()
        tmp=out.with_suffix('.part')
        with tmp.open('wb') as fd:np.savez(fd,digest=digest,perch=v)
        tmp.replace(out)
    print('available',len(files),flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for j,_ in enumerate(pool.map(run,files),1):
            if j%64==0 or j==len(files):print('Perch',j,flush=True)
if __name__=='__main__':main()
