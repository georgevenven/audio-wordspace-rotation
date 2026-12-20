"""Reproduce frozen edit sensitivities on the manifest without reading targets."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import csv
import importlib.util
import io
import json
import os
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
OLD=BASE/'beans_probes'
SPLIT=BASE/'beans_edit_split'
sys.path[:0]=[str(OLD),str(BASE/'beans_groups')]
import song,perch
from features import path_map

spec=importlib.util.spec_from_file_location('edit_operators',OLD/'prepare.py')
ops=importlib.util.module_from_spec(spec)
spec.loader.exec_module(ops)
ORDER='BJELMNX'
NAMES=('perch','song','mel')

def read(path):
    return json.loads(path.read_text())

def state():
    cfg={}
    for k in NAMES:
        f=OLD/'state'/f'{k}.npz'
        assert sha256(f.read_bytes()).hexdigest()==read(SPLIT/'previous/origin.json')['state/'+f.name]
        with np.load(f) as z:
            cfg[k]=z['mean'],z['raw_change'][480:,[0,1,2,4,5,6,7]]
    return cfg

def scores(x,mu,bank):
    if x.ndim==2:
        x=x[:,None,:]
    v=x.astype(float)-mu
    v/=np.linalg.norm(v,axis=2,keepdims=True)
    w=np.ones(1) if v.shape[1]==1 else np.array([.50,.24,.13,.13])
    z=(v*np.sqrt(w[None,:,None])).reshape(9,-1)
    assert np.allclose(np.linalg.norm(z,axis=1),1)
    a=z[[0,2,0,0,0,0,0]]
    b=z[[1,3,4,5,6,7,8]]
    d=1-np.sum(a*b,axis=1)
    assert np.allclose(d,.5*np.sum((a-b)**2,axis=1),atol=1e-12)
    digits=np.minimum(9,((bank<=d).sum(0)*10)//len(bank))
    return d.tolist(),''.join(map(str,digits))

def main():
    for line in (ROOT/'selection.sha256').read_text().splitlines():
        h,p=line.split('  ',1)
        assert sha256((ROOT/p).read_bytes()).hexdigest()==h
    selected=read(ROOT/'manifest.json')
    with (SPLIT/'transfer_blind.csv').open() as f:
        prev={r['path']:r for r in csv.DictReader(f)}
    assert len(selected)==len(set(selected))==270 and set(selected)<=set(prev)
    cfg=state()
    refs={k:ref.tolist() for k,(_,ref) in cfg.items()}
    (ROOT/'reference.json').write_text(json.dumps(refs,separators=(',',':'))+'\n')
    files=path_map()
    sess=perch.net()
    net=song.setup()
    start=time.monotonic()
    dest=lambda i:ROOT/'cache'/f'{i:03}.json'
    todo=[i for i in range(len(selected)) if not dest(i).exists()]
    print('pending',len(todo),'device',net.device,flush=True)
    def cpu(i):
        p=selected[i]
        f=files[p]
        assert sha256(f.read_bytes()).hexdigest()==f.stem
        y,offset=ops.excerpt(ops.load(f))
        digest=sha256(y.tobytes()).hexdigest()
        assert digest==prev[p]['digest'] and offset==int(prev[p]['start_sample'])
        assert np.any(y) and len(y)==int(prev[p]['samples'])
        row=dict(path=p,digest=digest,offset=offset,samples=len(y),direct=ops.describe(y))
        # Drop the phase-vocoder pitch edit while retaining the original vector order.
        waves=ops.edits(y)[[0,1,2,3,4,6,7,8,9]]
        p_in=np.stack([perch.windows(t)[0] for t in waves]).astype(np.float32)
        p_out=sess.run(['embedding'],{'inputs':p_in})[0]
        buf=io.BytesIO()
        np.savez(buf,audio=waves,digest=digest)
        buf.seek(0)
        _,d,spec,weights=song.cpu_batch(buf)
        return i,row,p_out,(p,d,spec,weights)

    if todo:
        cpu(todo[0])
        with ThreadPoolExecutor(max_workers=5) as workers:
            for b in range(0,len(todo),18):
                for i,row,v,cell in workers.map(cpu,todo[b:b+18]):
                    x=song.run_batch(net,cell)
                    x['perch']=v
                    for k in NAMES:
                        raw,digits=scores(x[k],*cfg[k])
                        row[k]=digits
                        row[k+'_delta']=raw
                    file=dest(i)
                    tmp=file.with_suffix('.tmp')
                    tmp.write_text(json.dumps(row,allow_nan=False)+'\n')
                    tmp.replace(file)
                print(min(b+18,len(todo)),len(todo),round(time.monotonic()-start,1),flush=True)
    result=[read(dest(i)) for i in range(len(selected))]
    assert [r['path'] for r in result]==selected and len({r['digest'] for r in result})==len(selected)
    for k in NAMES:
        prior=np.array([[int(prev[r['path']][k+'_'+tag]) for tag in 'BJ'] for r in result])
        deciles=np.array([list(map(int,r[k][:2])) for r in result])
        dist=np.array([[float(prev[r['path']][k+'_'+tag+'_distance']) for tag in 'BJ'] for r in result])
        delta=abs(np.array([r[k+'_delta'][:2] for r in result])-dist)
        print(k,'decile matches',int((prior==deciles).sum()),'of',len(result)*2,'worst distance error',delta.max(),flush=True)
        assert delta.max()<.0001
    (ROOT/'evidence.json').write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':
    main()
