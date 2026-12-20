"""Apply the fixed two-edit rule to the disjoint local panel. No target labels read here."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import time
import json
import sys
import csv
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy import signal

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'beans_probes'
sys.path[:0]=[str(OLD),str(ROOT.parent/'beans_groups')]
import song,perch
from features import path_map
from anchors import load
sys.path.insert(0,str(ROOT))
from predict import verify

def read(f):
    return json.loads(f.read_text())

def excerpt(raw):
    y=raw[:len(raw)//800*800]
    assert len(y)>=16000 and np.isfinite(y).all()
    start=0
    if len(y)>80000:
        v=signal.sosfilt(signal.butter(3,[155.,7600.],fs=16000,btype='bandpass',output='sos'),y)
        power=np.mean(v.reshape(-1,800)**2,axis=1)
        weight=np.log1p(power/(np.percentile(power,15)+power.max()*1.e-5+1.e-16))
        start=int(np.argmax(np.convolve(weight,np.ones(100),mode='valid'))*800)
        y=y[start:start+80000]
    return norm(y),start

def norm(x):
    return (x/max(abs(x).max(),1e-12)*.8).astype('float32')

def variants(y):
    chunks=y.reshape(-1,800).copy()
    w=np.sin(np.linspace(0,np.pi/2,32))**2
    chunks[:,:32]*=w
    chunks[:,-32:]*=w[::-1]
    perm=np.random.default_rng(70536+len(y)).permutation(len(chunks))
    return np.stack([norm(t) for t in (y,y[::-1],chunks.ravel(),chunks[perm].ravel())])

def select(paths,blocked):
    metadata=ROOT.parent/'beans_crow/cache/metadata.parquet'
    assert sha256(metadata.read_bytes()).hexdigest()=='1ae8b0a890b71a0dcc8cb4b96806315aeaa50f5a9c04082ecdf21cfc53c1776f'
    items=pq.read_table(metadata,columns=['audio_paths','source_file_paths','source_audio_ids'],
          filters=[('task','in',['bird-presence','amphibian-presence','insect-presence','mammal-presence'])]).to_pylist()
    identity={}
    for r in items:
        path=r['audio_paths'][0]
        key=(r['source_file_paths'][0],r['source_audio_ids'][0])
        identity.setdefault(path,set()).add(key)
    assert set(identity)==set(paths)
    used_obs={a for p in blocked for a,b in identity[p]}
    used_sound={b for p in blocked for a,b in identity[p]}
    short=overlap=0
    selected=[]
    for p in sorted(set(paths)-blocked):
        if any(obs in used_obs or sound in used_sound for obs,sound in identity[p]):
            overlap+=1
            continue
        if sf.info(paths[p]).duration<1:
            short+=1
            continue
        used_obs.update(a for a,b in identity[p])
        used_sound.update(b for a,b in identity[p])
        selected.append(p)
    return selected,dict(files=len(paths),excluded=len(blocked),short=short,overlap=overlap,eligible=len(selected))

def state():
    config={}
    for enc in ('perch','song','mel'):
        name='state/'+enc+'.npz'
        f=OLD/name
        assert sha256(f.read_bytes()).hexdigest()==read(ROOT/'previous/origin.json')[name]
        with np.load(f) as z:
            config[enc]=(z['mean'],z['raw_change'][480:,:2])
    return config

def quantized(v,mu,ref):
    if v.ndim==2:
        v=v[:,None,:]
    blocks=v.astype(float)-mu
    blocks/=np.linalg.norm(blocks,axis=2,keepdims=True)
    w=np.array([.50,.24,.13,.13]) if blocks.shape[1]==4 else np.ones(1)
    z=(blocks*np.sqrt(w[None,:,None])).reshape(4,-1)
    d=1-(z[::2]*z[1::2]).sum(1)
    assert np.isfinite(d).all()
    decile=np.minimum(9,((ref<=d).sum(0)*10)//len(ref))
    return d,decile

def run():
    verify('locked.sha256')
    paths=path_map()
    facts=read(OLD/'facts.json')
    selected,counts=select(paths,{v['path'] for v in facts})
    print('Selection',counts,flush=True)
    config=state()
    session=perch.net()
    model=song.setup()

    def process(p):
        f=paths[p]
        assert sha256(f.read_bytes()).hexdigest()==f.stem
        y,offset=excerpt(load(f))
        row=dict(path=p,digest=sha256(y.tobytes()).hexdigest(),start_sample=offset,samples=len(y))
        if not np.any(y):
            return row,None,None
        waves=variants(y)
        x=np.stack([perch.windows(t)[0] for t in waves]).astype('float32')
        v=session.run(['embedding'],{'inputs':x})[0]
        buffer=io.BytesIO()
        np.savez(buffer,audio=waves,digest=row['digest'])
        buffer.seek(0)
        _,dig,spec,weights=song.cpu_batch(buffer)
        return row,v,(p,dig,spec,weights)

    def finish(res):
        row,v,cell=res
        if cell is None:
            return row
        feats=song.run_batch(model,cell)
        feats['perch']=v
        for name,settings in config.items():
            d,b=quantized(feats[name],*settings)
            for edit,delta,code in zip('BJ',d,b):
                row[name+'_'+edit+'_distance']=float(delta)
                row[name+'_'+edit]=int(code)
            row[name+'_score']=int(b.sum())
            row[name+'_bird']=int(b.sum()>=9)
        return row

    close={k:[] for k in config}
    for i in np.linspace(0,479,16,dtype=int):
        row=finish(process(facts[i]['path']))
        assert row['digest']==facts[i]['digest']
        for k in config:
            prev=read(ROOT/'evidence.json')[i][k]
            prior=np.load(ROOT/'previous'/(k+'_distances.npy'))
            assert prev[:2]==str(row[k+'_B'])+str(row[k+'_J'])
            close[k].append(float(max(abs(row[k+'_'+j+'_distance']-prior[i,h]) for h,j in enumerate('BJ'))))
    counts['max_difference']={k:max(v) for k,v in close.items()}
    print('16 excerpt and decimal score checks',counts['max_difference'],flush=True)
    seen={v['digest'] for v in facts}
    counts.update(silent=0,duplicate=0)
    dest=ROOT/'transfer_blind.csv'
    rows=[]
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=5) as pool, dest.with_suffix('.part').open('w',newline='') as f:
        for j in range(0,len(selected),32):
            for res in pool.map(process,selected[j:j+32]):
                row=finish(res)
                if 'perch_score' not in row:
                    counts['silent']+=1
                    continue
                if row['digest'] in seen:
                    counts['duplicate']+=1
                    continue
                seen.add(row['digest'])
                if not rows:
                    writer=csv.DictWriter(f,fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                rows.append(row)
            if j%256==0:
                f.flush()
                print('scored',len(rows),'seconds',round(time.monotonic()-start,1),flush=True)
    counts['new']=len(rows)
    assert counts['new']+counts['silent']+counts['duplicate']==counts['eligible']
    dest.with_suffix('.part').replace(dest)
    (ROOT/'transfer_selection.json').write_text(json.dumps(counts,indent=1)+'\n')
    print(counts,flush=True)

if __name__=='__main__':
    run()
