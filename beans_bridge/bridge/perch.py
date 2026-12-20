"""Frozen Perch 2.0 windows. Expose learned prototype matches in time without fitting an extra head."""
from pathlib import Path
import sys,os,time,math,csv
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
import soundfile as sf, numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.signal import resample_poly
ASSET=BASE/'beans_gap/perch'
MODEL=ASSET/'perch_v2.onnx'
ORT=ROOT/'tools/ort'
ALTER='/home/george-vengrovski/anaconda3/envs/tweetybert/lib/python3.11/site-packages'
SCENES=[*T3,'t3-vocalization-cooccurrence-binary','t3-vocalization-referring-mcq','t3-species-count-oe','t3-frequency-range-description','t3-vocalization-count-total-oe','t3-vocalization-count-per-species-oe']
def session(gpu=True):
    assert hashfile(MODEL)=='bf0c8467a924cb074663970ca4a0ab1e143602121930209657d0dff5d5cefa1f'
    if gpu:
        import torch
        sys.path.insert(0,str(ORT))
    sys.path.append(ALTER)
    import onnxruntime as ort
    op=ort.SessionOptions();op.intra_op_num_threads=2;op.inter_op_num_threads=1
    provider='CUDAExecutionProvider' if gpu else 'CPUExecutionProvider'
    providers=[(provider,dict(cudnn_conv_algo_search='HEURISTIC',arena_extend_strategy='kSameAsRequested',use_tf32='0'))] if gpu else [provider]
    rt=ort.InferenceSession(str(MODEL),sess_options=op,providers=providers)
    assert rt.get_providers()[0]==provider,rt.get_providers()
    return rt
def head():
    f=ROOT/'cache/perch_head.npz'
    if not f.exists():
        sys.path.append(ALTER)
        import onnx
        from onnx.numpy_helper import to_array
        g=onnx.load(str(MODEL)).graph
        def arr(s):return to_array(next(x for x in g.initializer if x.name.endswith(s)))
        w=arr('protopnet_logits/dot_general6_reshaped_0').T.reshape(14795,4,1536).copy()
        a=arr('arith.constant62')[0];b=arr('arith.constant61')[0]
        assert (a>=0).all() and w.shape==(14795,4,1536)
        np.savez(f,w=w,a=a,b=b)
    with np.load(f) as k:return k['w'],k['a'],k['b']
def read(p,cap,shift=1):
    with sf.SoundFile(p) as f:
        rate=f.samplerate
        y=f.read(int(cap*rate),dtype='float32',always_2d=True).mean(axis=1)
    if rate*shift!=32000:y=resample_poly(y,32000,int(round(rate*shift)))
    assert np.isfinite(y).all() and len(y)>0
    return y
def positions(length,stride):
    # Regular windows, with a last aligned-to-end pass when the tail is short.
    last=max(0,length-160000)
    pos=list(range(0,last+1,stride))
    if last>pos[-1] and last-pos[-1]>3200:pos.append(last)
    elif last>pos[-1] and last:pos[-1]=last if len(pos)>1 else 0
    if pos[-1]+160000<length:pos.append(last)
    return pos
def windows(p,cap,stride=80000,shift=1):
    y=read(p,cap,shift)
    starts=positions(len(y),stride)
    x=np.stack([np.pad(y[start:start+160000],(0,max(0,160000+start-len(y)))) for start in starts])
    x-=x.mean(1,keepdims=True)
    peak=abs(x).max(1,keepdims=True)
    x*=.25/np.maximum(peak,1e-8)
    return x,dict(samples=len(y),offsets=np.asarray(starts),peak=peak[:,0])
def pattern(spat,head,idx):
    w,a,b=head
    z=spat.astype('f')
    z=z/(np.linalg.norm(z,axis=-1,keepdims=True)+1.e-5)
    s=(z.reshape(-1,1536)@w[idx].reshape(-1,1536).T).reshape(*z.shape[:-1],len(idx),4)
    return s*a[idx],b[idx]
def smoke():
    path=locate(jread(D/(T3[0]+'.json'))[0]['paths'][0])
    x,_=windows(path,30);x=x[:3]
    rt=session();print('session',rt.get_providers(),x.shape,flush=True)
    start=time.time()
    y,z,l=rt.run(['embedding','spatial_embedding','label'],{'inputs':x})
    print('time',time.time()-start)
    idx=np.unique(np.hstack((np.arange(0,14795,26),l.argmax(1))))
    h=head()
    s,b=pattern(z,h,idx)
    print('max errors embedding and logits',np.max(abs(z.mean((1,2))-y)),np.max(abs(s.max((1,2)).sum(-1)+b-l[:,idx])))
    assert np.max(abs(s.max((1,2)).sum(-1)+b-l[:,idx]))<2e-4
    cpu=session(False)
    y2,z2,l2=cpu.run(['embedding','spatial_embedding','label'],{'inputs':x})
    print('max CPU delta',np.max(abs(l-l2)),'top-1 match',np.mean(l.argmax(1)==l2.argmax(1)))
    print('peak score',l.max(1))
    assert np.max(abs(l-l2))<.05
def process(rt,tag,task_list,cap,stride=80000,shift=1,batch=10):
    q=questions(task_list)
    assert set(q)==set(task_list)
    for k,v in q.items():
        p=D/(k+'.json')
        if p.exists():assert jread(p)==v
        else:save(p,v,True)
    dest=ROOT/'cache'/tag;dest.mkdir(exist_ok=True)
    needed=sorted({p for v in q.values() for x in v for p in x['paths']})
    paths=[locate(p,False) for p in needed if not (dest/(Path(p).stem+'.npz')).exists()]
    print(tag,'total',len(needed),'missing',paths.count(None),'cached',len(needed)-len(paths),flush=True)
    paths=[p for p in paths if p]
    started=time.time()
    # Never request or save species predictions on the in-context audio matching tasks.
    outputs=['embedding','spatial_embedding'] if tag.startswith('t4') else (['label'] if tag.startswith('t2') else ['spatial_embedding','label'])
    names=dict(embedding='e',spatial_embedding='z',label='l')
    def cpu(p):return windows(p,cap,stride,shift)
    done=0
    with ThreadPoolExecutor(max_workers=3) as pool:
        for j in range(0,len(paths),32):
            ps=paths[j:j+32];items=list(pool.map(cpu,ps))
            x=np.concatenate([a[0] for a in items])
            values=[rt.run(outputs,{'inputs':x[i:i+batch]}) for i in range(0,len(x),batch)]
            outs=[np.concatenate(v) for v in zip(*values)]
            left=0
            for p,(chunk,attr) in zip(ps,items):
                right=left+len(chunk)
                for key,v in zip(outputs,outs):
                    arr=v[left:right];assert np.isfinite(arr).all()
                    attr[names[key]]=arr.astype('f2' if key=='spatial_embedding' else 'f4')
                out=dest/(p.stem+'.npz')
                with out.with_suffix('.tmp').open('wb') as f:np.savez(f,**attr)
                out.with_suffix('.tmp').replace(out)
                left=right;done+=1
            assert left==len(x)
            if not j%160 or done==len(paths):print(tag,done,'/',len(paths),round(time.time()-started,1),'s',flush=True)
if __name__=='__main__':
    if len(sys.argv)==1:smoke()
    else:
        model=session()
        for name in sys.argv[1:]:
            if name=='t4':process(model,name,list(T4.values()),10)
            elif name=='t3':process(model,name,SCENES,30)
            elif name=='t2':process(model,name,LABELS,10)
            elif name=='t2down':process(model,name,LABELS,10,shift=.86)
            elif name=='t2up':process(model,name,LABELS,10,shift=1.14)
            else:raise ValueError(name)
