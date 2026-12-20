"""Frozen BirdNET 2.4 local scores for T3, from the first 30 seconds only."""
from perch import SCENES,read,ORT,ALTER
from common import *
import numpy as np,sys,time
from scipy.signal import resample_poly
from concurrent.futures import ThreadPoolExecutor
import soundfile as sf
MODEL=ROOT/'models/BirdNET_v2.4_fp32.onnx'
def session(gpu=True):
    assert hashfile(MODEL)=='f49b686838f62fc8c5bcb4364cd514c64882f6fd666c204aa5d4eb80a7795264'
    if gpu:
        import torch
        sys.path.insert(0,str(ORT))
    sys.path.append(ALTER);import onnxruntime as ort
    op=ort.SessionOptions();op.intra_op_num_threads=2;op.inter_op_num_threads=1;op.log_severity_level=3
    provider='CUDAExecutionProvider' if gpu else 'CPUExecutionProvider'
    return ort.InferenceSession(str(MODEL),sess_options=op,providers=[(provider,dict(cudnn_conv_algo_search='HEURISTIC',arena_extend_strategy='kSameAsRequested',use_tf32='0'))] if gpu else [provider])
def cpu(p,mode):
    with sf.SoundFile(p) as f:
        sr=f.samplerate;y=f.read(30*sr,dtype='float32',always_2d=True).mean(axis=1)
    if sr!=48000:y=resample_poly(y,48000,sr)
    n=len(y)
    if mode=='main':width,step=144000,48000
    elif mode=='local':width,step=48000,24000
    else:raise ValueError(mode)
    starts=list(range(0,max(0,n-width)+1,step))
    if n-width>starts[-1] and n-width-starts[-1]>step//5:starts.append(n-width)
    elif n>width and len(starts)>1:starts[-1]=n-width
    # Short segments are looped for local scoring. No audio beyond the cap.
    x=np.stack([np.resize(y[i:i+width],144000) for i in starts]).astype('f')
    return x,dict(seconds=n/48000,centers=(np.array(starts)+min(width,n)*.5)/48000)
def predict(rt,x):
    return rt.run(['output'],{'input':x})[0]
def smoke():
    p=locate(jread(D/(T3[0]+'.json'))[1]['paths'][0])
    rt=session();print(rt.get_providers())
    x=cpu(p,'main')[0][:3]
    out=predict(rt,x)
    ref=predict(session(False),x)
    assert out.shape==(len(x),6522)
    print('shape',out.shape,'max',out.max(1),'cpu diff',np.max(abs(ref-out)),'agree',out.argmax(1)==ref.argmax(1))
    assert np.max(abs(ref-out))<.07
def main(rt,mode):
    dest=ROOT/'cache'/('bn_'+mode);dest.mkdir(exist_ok=True)
    files=sorted({p for a in questions(SCENES).values() for x in a for p in x['paths']})
    todo=[locate(p) for p in files if not (dest/(Path(p).stem+'.npz')).exists()]
    print(mode,len(todo),'/',len(files),flush=True)
    count=0;started=time.time()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for j in range(0,len(todo),12):
            ps=todo[j:j+12]
            pieces=list(pool.map(lambda p:cpu(p,mode),ps));x=np.concatenate([a[0] for a in pieces])
            result=np.concatenate([predict(rt,x[i:i+12]) for i in range(0,len(x),12)])
            assert np.isfinite(result).all()
            left=0
            for p,(a,attrs) in zip(ps,pieces):
                out=dest/(p.stem+'.npz')
                with out.with_suffix('.tmp').open('wb') as f:np.savez(f,l=result[left:left+len(a)].astype('f2'),**attrs)
                out.with_suffix('.tmp').replace(out);left+=len(a);count+=1
            assert left==len(x)
            if j%180==0 or count==len(todo):print(mode,count,'/',len(todo),'seconds',round(time.time()-started,2),flush=True)
if __name__=='__main__':
    if len(sys.argv)==1:smoke()
    else:
        rt=session()
        for k in sys.argv[1:]:main(rt,k)
