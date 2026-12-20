"""Assemble real audio, extract 50 ms features, and build a task-independent alphabet."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import io
import subprocess
import sys
import numpy as np
from scipy.cluster.hierarchy import linkage,cut_tree
from scipy.signal import resample_poly
import soundfile as sf

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from common import BASE,ROOT,ALPHA,order,read,save,check

SR=16000
N=6400
TICK=800
GAPS=[1600,6400,1600]
FLAC=ROOT/'cache/flac'
FADE=np.sin(np.linspace(0,np.pi/2,80))**2


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def rms(x):
    return float(np.mean(x.astype(float)**2)**.5)


def load_fg(taxon,info):
    folder=BASE/('beans_crow' if taxon=='crow' else 'beans_tier4')
    path=folder/'cache'/Path(info['path']).name
    assert sha256(path.read_bytes()).hexdigest()==path.stem
    y,sr=sf.read(path,dtype='float64')
    assert y.ndim==1 and sr%SR==0 and np.isfinite(y).all()
    digest=sha256(y.tobytes()).hexdigest()
    if sr!=SR:
        y=resample_poly(y,1,sr//SR)
    if len(y)<N:
        pos=-((N-len(y))//2)
        y=np.pad(y,(-pos,N-len(y)+pos))
    else:
        energy=np.r_[0,np.cumsum(y*y)]
        pos=int((energy[N:]-energy[:-N]).argmax())
        y=y[pos:pos+N].copy()
    assert len(y)==N and rms(y)>1e-8
    return y,dict(start=int(pos),sample_rate=sr,pcm_hash=digest,segment_hash=sha256(y.tobytes()).hexdigest())


def lengthen(y):
    raw=['-t','f32','-L','-r','16000','-c','1','-']
    cmd=['sox','-D',*raw,*raw,'tempo','-s','0.666666666667']
    result=subprocess.run(cmd,input=np.asarray(y*.65/max(abs(y)),dtype='<f4').tobytes(),capture_output=True,check=True)
    assert not result.stderr,result.stderr
    a=np.frombuffer(result.stdout,dtype='<f4').astype(float)
    assert len(a)==9600
    return a


def shape(y,slow=False):
    v=lengthen(y) if slow else y.copy()
    v[:80]*=FADE
    v[-80:]*=FADE[::-1]
    assert rms(v)>1e-8
    return v/rms(v)


def peak(v):
    return np.asarray(v*(.78/np.max(abs(v))),dtype=np.float32)


def store_audio(key,x):
    path=FLAC/(key+'.flac')
    sf.write(path,x,SR,format='FLAC',subtype='PCM_16')
    data,sr=sf.read(path)
    assert sr==SR and np.array_equal(data.shape,x.shape) and np.max(abs(data-x))<=1./32768
    return dict(name=path.name,samples=len(x),sha256=sha256(path.read_bytes()).hexdigest())


def build(r):
    loaded=[load_fg(r['taxon'],f) for f in r['files']]
    refs=[peak(shape(t[0])) for t in loaded[:2]]
    q=[shape(t[0],j==r['stretch']) for j,t in enumerate(loaded[2:])]
    intervals=[]
    total=sum(map(len,q))+sum(GAPS)
    bg=r['bg']
    p=BASE/'beans_energy/cache/flac'/('%03d.flac'%bg['index'])
    assert sha256(p.read_bytes()).hexdigest()==bg['flac_sha256']
    x,sr=sf.read(p)
    assert sr==SR and len(x)>=total
    start=(len(x)-total)//2
    background=x[start:start+total]
    assert rms(background)>1e-8
    background=background*(.25/rms(background))
    y=background.copy()
    pos=0
    for j,c in enumerate(q):
        intervals.append([pos,pos+len(c)])
        y[pos:pos+len(c)]+=c
        pos+=len(c)+(GAPS[j] if j<3 else 0)
    assert pos==total
    scene=peak(y)
    parts=refs+[scene[a:b] for a,b in intervals]
    assert all(len(v) in (6400,9600) for v in parts)
    if r['panel']=='replay':
        for j,ch in enumerate(r['slots']):
            if ch in 'LR' and r['stretch']!=j:
                assert np.allclose(q[j],shape(loaded['LR'.index(ch)][0]))
                assert not np.array_equal(parts[2+j],refs['LR'.index(ch)])
    clips=[store_audio(r['id']+suffix,w) for suffix,w in zip('abq',[*refs,scene])]
    return parts,dict(id=r['id'],files=[z[1] for z in loaded],intervals=intervals,
                      background_start=start,background_relative_db=[20*np.log10(rms(background[a:b])) for a,b in intervals],
                      clips=clips,hashes=[sha256(w.tobytes()).hexdigest() for w in parts])


def cpu(parts,song):
    cells=[]
    for n in (6400,9600):
        ids=[j for j,t in enumerate(parts) if len(t)==n]
        if not ids:
            continue
        y=np.stack([parts[j] for j in ids])
        buf=io.BytesIO()
        np.savez(buf,audio=y,digest=sha256(y.tobytes()).hexdigest())
        buf.seek(0)
        _,_,spec,_=song.cpu_batch(buf)
        assert spec.shape==(len(ids),128,n//80)
        cells.extend((j,m) for j,m in zip(ids,spec))
    return [v for _,v in sorted(cells)]


def features(net,specs):
    import torch
    with torch.inference_mode():
        n=[m.shape[1] for m in specs]
        x=torch.zeros((len(n),1,128,1000),device=net.device)
        for j,m in enumerate(specs):
            x[j,0,:,:n[j]]=(torch.as_tensor(m,device=net.device)-net.mean)/net.std
        valid=torch.tensor(n,dtype=torch.long,device=net.device)
        z,_=net.core.forward_encoder_inference(x,encoder_layer_idx=5,valid_timebins=valid)
        z=z.reshape(len(n),4,1000,-1).permute(0,2,1,3).reshape(len(n),1000,-1)
        out=[]
        for i,m in enumerate(specs):
            a=z[i,:n[i]].cpu().numpy().astype(float)
            mel=m.T.astype(float)
            mel-=mel.mean(axis=1,keepdims=True)
            out.append(dict(song=a.reshape(-1,10,1536).mean(1),mel=mel.reshape(-1,10,128).mean(1)))
        return out


def convert(outputs,key,case):
    frames=[a[key] for a in outputs]
    boundary=np.cumsum([len(w) for w in frames])[:-1]
    x=np.concatenate(frames)
    assert np.isfinite(x).all()
    # No class labels, order variables, or similarity-to-answer scores enter the alphabet.
    z=unit(x-x.mean(axis=0,keepdims=True))
    tree=linkage(z,method='average',metric='cosine')
    ids=cut_tree(tree,n_clusters=len(ALPHA)).ravel()
    assert set(ids)==set(range(len(ALPHA)))
    letters=order('symbols/'+case,ALPHA)
    codes=[''.join(letters[v] for v in s) for s in np.split(ids,boundary)]
    # Save a separate continuous baseline. This matrix never goes to Astra.
    slices=np.split(z,boundary)
    sims=[]
    for q in slices[2:]:
        row=[]
        for ref in slices[:2]:
            m=q@ref.T
            row.append(float(.5*(m.max(0).mean()+m.max(1).mean())))
        sims.append(row)
    return codes,sims


def main():
    check('source.sha256')
    sys.path.insert(0,str(BASE/'beans_probes'))
    import song
    net=song.setup()
    assert song.REV=='d47970abb03ad01c575bd98ed21932283d00eaa0'
    rows=read('cases.json')
    FLAC.mkdir(parents=True,exist_ok=True)
    meta=[]
    strings=[]
    continuous=[]
    with ThreadPoolExecutor(max_workers=5) as pool:
        for start in range(0,len(rows),4):
            group=rows[start:start+4]
            signals=list(pool.map(build,group))
            meta.extend(m for _,m in signals)
            packed=list(pool.map(lambda a:cpu(a[0],song),signals))
            specs=[s for trial in packed for s in trial]
            outputs=features(net,specs)
            if start==0:
                for j in [0,1,next(i for i,s in enumerate(specs) if s.shape[1]==120)]:
                    alone=features(net,[specs[j]])[0]
                    for k in ('song','mel'):
                        a=alone[k]
                        assert np.linalg.norm(outputs[j][k]-a)/np.linalg.norm(a)<.001
            for j,r in enumerate(group):
                codes={'id':r['id']}
                baseline={'id':r['id']}
                for k in ['song','mel']:
                    codes[k],baseline[k]=convert(outputs[6*j:6*j+6],k,r['key'])
                    assert list(map(len,codes[k]))==[8,8]+[12 if i==r['stretch'] else 8 for i in range(4)]
                strings.append(codes)
                continuous.append(baseline)
            if (start+len(group))%24==0:
                print('Scenes processed',start+len(group),flush=True)
    for hash_key in ('pcm_hash','segment_hash'):
        seen={}
        for row in meta:
            for info in row['files']:
                h=info[hash_key]
                assert h not in seen or seen[h]==row['id'],(row['id'],seen.get(h))
                seen[h]=row['id']
        assert len(seen)==472
    for k in ['song','mel']:
        counts=[len(set(s)) for d in strings for s in d[k]]
        shared=[any(set(s)&set(''.join(d[k][:2]))) for d in strings for s in d[k][2:]]
        print(k,'mean alphabet size per excerpt',round(np.mean(counts),2),'with reference overlap',sum(shared),'of',len(shared))
    print('Verified 472 distinct source waveforms and crops, all 288 FLACs and 96 scene intervals.')
    save('audio.json',meta)
    save('codes.json',strings)
    save('continuous.json',continuous)


if __name__=='__main__':
    main()
