"""Process cached files using the pinned Perch ONNX graph. Checkpoints contain no targets."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import json,sys,os
from hashlib import sha256
import numpy as np
from scipy.special import softmax

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from perch_run import MODEL,ort,windows,excerpt

def process(block,inputs,sess):
    out=ROOT/'outputs'/f'{block:04}.npz'
    frames=[];owner=[];digests=[];silent=[]
    for i,p in enumerate(inputs):
        path=ROOT/'cache'/Path(p).name
        assert sha256(path.read_bytes()).hexdigest()==path.stem
        y=excerpt(path)
        digests.append(sha256(y.tobytes()).hexdigest())
        silent.append(not np.any(y))
        chunks=windows(y)
        owner.extend([i]*len(chunks));frames.extend(chunks)
    scores,v=sess.run(['label','embedding'],{'inputs':np.stack(frames).astype('float32')})
    assert scores.shape==(len(frames),14795) and np.isfinite(scores).all()
    assert v.shape==(len(frames),1536) and np.isfinite(v).all()
    with out.with_suffix('.tmp').open('wb') as f:
        np.savez(f,paths=inputs,owner=owner,logits=scores,emb=v,sha=digests,silent=silent)
    out.with_suffix('.tmp').replace(out)
    return len(inputs)

def main():
    paths=json.loads((ROOT/'extra.json').read_text())
    chunks={i//8:paths[i:i+8] for i in range(0,len(paths),8)}
    jobs={b:z for b,z in chunks.items() if not (ROOT/'outputs'/f'{b:04}.npz').exists() and all((ROOT/'cache'/Path(p).name).exists() for p in z)}
    print('available',len(jobs),'of',len(chunks),'blocks',flush=True)
    if not jobs:return
    assert sha256(MODEL.read_bytes()).hexdigest()=='bf0c8467a924cb074663970ca4a0ab1e143602121930209657d0dff5d5cefa1f'
    opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
    opts.add_session_config_entry('session.intra_op.allow_spinning','0')
    net=ort.InferenceSession(str(MODEL),sess_options=opts,providers=['CPUExecutionProvider'])
    # Warm the resampler once, before concurrent inference.
    excerpt(ROOT/'cache'/Path(next(iter(jobs.values()))[0]).name)
    total=0
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures=[pool.submit(process,b,z,net) for b,z in jobs.items()]
        for i,f in enumerate(as_completed(futures),1):
            total+=f.result()
            if i%20==0 or i==len(jobs):print(total,'clips completed',flush=True)
if __name__=='__main__':main()
