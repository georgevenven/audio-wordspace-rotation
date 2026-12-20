"""Time and frequency removal experiments for individual publication-prefix audio windows.
The classifier is fixed. No text, species options, or labels enter this extraction.
"""
from common import *
from birdnet import session,predict
from concurrent.futures import ThreadPoolExecutor
from scipy.fft import rfft,irfft,rfftfreq
from scipy.signal import resample_poly
import soundfile as sf,numpy as np,time,sys
NS=144000
SR=48000
HZ=np.array([450,1050,1750,2500,3300,4200,5300,6600,8250],float)
WIDTH=np.array([380,440,490,530,580,720,900,1050,1300],float)
NT=9
def makebank():
    hz=rfftfreq(NS,1/SR)
    stop=1-.98*np.exp(-.5*((hz[None,:]-HZ[:,None])/WIDTH[:,None])**4)
    t=(np.arange(NS)+.5)/NS
    centers=(np.arange(NT)+.5)/NT
    holes=np.clip((abs(t[None,:]-centers[:,None])*NT-.43)*7,0,1)
    # A raised cosine transition reduces edge artifacts. Preserve a little background.
    return stop.astype('f'),(.015+.985*(.5-.5*np.cos(np.pi*holes))).astype('f')
STOP,HOLES=makebank()
DEPTH=1+len(HZ)+NT
def pack(p):
    with sf.SoundFile(p) as f:
        sr=f.samplerate;y=f.read(30*sr,dtype='float32',always_2d=True).mean(1)
    if sr!=SR:y=resample_poly(y,SR,sr)
    last=max(0,len(y)-NS)
    starts=np.rint(np.linspace(0,last,1+int(np.ceil(last/NS)))).astype(int)
    r=np.stack([np.resize(y[i:i+NS],NS) for i in starts]).astype('f')
    return r,dict(positions=starts/SR,duration=len(y)/SR)
def intervene(r):
    f=irfft(STOP[None,:,:]*rfft(r,axis=1)[:,None,:],axis=-1)
    t=r[:,None,:]*HOLES[None,:,:]
    allx=np.concatenate([r[:,None,:],f,t],axis=1)
    return allx.reshape(-1,NS)
def main():
    rt=session();dest=ROOT/'cache/occlude';dest.mkdir(exist_ok=True)
    tasks=T3+['t3-vocalization-cooccurrence-binary','t3-vocalization-referring-mcq']
    paths=sorted({locate(p) for group in questions(tasks).values() for r in group for p in r['paths']})
    todo=[p for p in paths if not (dest/(p.stem+'.npz')).exists()]
    print('pending',len(todo),'/',len(paths),'windows x',DEPTH,flush=True)
    start=time.time();views=0
    with ThreadPoolExecutor(max_workers=2) as pool:
        for j in range(0,len(todo),8):
            ps=todo[j:j+8]
            data=list(pool.map(pack,ps))
            plain=np.concatenate([w for w,_ in data]);v=[]
            for i in range(0,len(plain),6):
                x=intervene(plain[i:i+6])
                out=np.concatenate([predict(rt,x[a:a+19]) for a in range(0,len(x),19)])
                v.append(out.reshape(-1,DEPTH,6522))
                views+=len(x)
            allp=np.concatenate(v);left=0
            assert np.isfinite(allp).all()
            for p,(w,attrs) in zip(ps,data):
                values=allp[left:left+len(w)]
                destfile=dest/(p.stem+'.npz')
                with destfile.with_suffix('.part').open('wb') as fd:
                    np.savez(fd,raw=values[:,0],delta=(values[:,:1]-values[:,1:]).astype('f2'),**attrs)
                destfile.with_suffix('.part').replace(destfile);left+=len(w)
            if j%80==0 or j+len(ps)==len(todo):print(j+len(ps),'/',len(todo),views,'views',round(time.time()-start,1),'s',flush=True)
    print('done',flush=True)
if __name__=='__main__':main()
