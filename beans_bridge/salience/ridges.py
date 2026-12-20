"""A task-specific diagnostic for weak narrowband calls. No letter has a predetermined meaning."""
from filterbank import *
from scipy.ndimage import gaussian_filter1d,maximum_filter1d,binary_closing,label
from scipy.signal import fftconvolve
SLOPES=np.array([-750.,-300.,0.,180.,380.,570.,820.,1150.])
STEP=.01
DF=RATE/2048
def line(slope):
    f,t=np.mgrid[-11:12,-10:11]
    w=np.exp(-.5*((f-slope*STEP*t/DF)/.80)**2-.5*(t/6.)**2)
    return w/w.sum()
KERNELS=[line(s) for s in SLOPES]
def evidence(y):
    f,t,rows=stft(y,RATE,nperseg=2048,noverlap=1728)
    use=(f>=600)&(f<2600);f=f[use]
    raw=20*np.log10(np.abs(rows[use])+1.e-10)
    strength=raw-np.quantile(raw,.30,axis=1)[:,None]
    strength-=np.median(strength,axis=0,keepdims=True)
    strength=np.clip(strength,-9,30).astype('f')
    z=np.stack([fftconvolve(strength,k,mode='same') for k in KERNELS])
    # Coherent positive ridges with stronger peaks than their local flanks.
    best=z.max(0)
    confidence=best-.60*gaussian_filter1d(best,5.,axis=0)
    crest=(best==maximum_filter1d(best,5,axis=0))
    region=(f>1050)&(f<1880)
    curve=np.where(crest&region[:,None],confidence,-1.)
    t0=curve.argmax(0)
    quality=curve.max(0)
    tilt=SLOPES[z.argmax(0)[t0,np.arange(len(t))]]
    target=f[t0]
    return t,target,quality,tilt,curve,f
def features(y):
    t,p,v,s,allv,f=evidence(y)
    # Look for motion that persists beyond one STFT frame.
    q=np.maximum(0.,v-1.7)
    events,n=label(binary_closing(v>2.35,structure=np.ones(8),border_value=0))
    active=np.zeros(len(t),bool)
    marks=[]
    for j in range(1,n+1):
        pick=events==j
        if pick.sum()<10 or (v[pick]>2.35).sum()<7:continue
        active|=pick
        ix=np.flatnonzero(pick)
        start,end=ix[0],ix[-1]+1
        values=[]
        for a in np.array_split(ix,3):
            values.append(int(np.round(np.average(p[a],weights=q[a]+1.e-3)/25)*25))
        marks.append(dict(start=round(float(t[start]),2),end=round(float(t[end]),2),frequencies=values,
                       strength=round(float(q[pick].mean()),1),peak=round(float(q[pick].max()),1)))
    w=(q+.02)*active
    if w.sum()<1.e-6:w=np.exp(np.clip(3*(v-v.max()),-20,0))
    w/=w.sum()
    second=np.where(np.abs(f[:,None]-p)>75,allv,0.).max(0)
    dist=np.sqrt(np.maximum(0,((p-p@w)**2)@w))
    data=dict(duration=round(float(active.sum()*STEP),3),parallel=round(float(((second>2.35)&active).sum()*STEP),3),
        normalized_strength=float(np.quantile(v,.97)),events=len(marks),rise=float((s>300)@w),
        fall=float((s<-100)@w),flat=float((np.abs(s)<295)@w),pitch=float(w@p),spread=float(dist),
        width=float(np.mean((allv>1.9).sum(0))),ridges=marks)
    return data
def main():
    dest=FOCUS/'contours.json'
    data={}
    files=paths('gibbon')
    start=time.time()
    for j,p in enumerate(files,1):
        y=np.load(DEST/(p.stem+'.npy'))[0]
        data[p.stem]=features(y)
        if j%100==0:print(j,'of',len(files),round(time.time()-start,1),'seconds')
    save(dest,data,True)
    freeze(FOCUS/'contours.sha256',[FOCUS/'waveforms.sha256',dest,Path(__file__)])
    records=jread(D/(T4['gibbon']+'.json'))
    for i in range(3):
        for f in dict.fromkeys(Path(r['paths'][i]).stem for r in records):
            x=data[f]
            print('ABC'[i],f[:7],{k:round(v,2) for k,v in x.items() if k!='ridges'},x['ridges'])
    for group in ['query','background']:
        rows=[data[Path(r['paths'][-1]).stem] for r in records] if group=='query' else [data[Path(r['paths'][-2]).stem] for r in records if len(r['paths'])==5]
        print(group,len(rows),'with ridges',sum(x['duration']>0 for x in rows))
        print('quantiles',[(k,np.quantile([x[k] for x in rows],[.1,.25,.5,.75,.9]).round(2).tolist()) for k in ['duration','parallel','normalized_strength','events','spread']])
if __name__=='__main__':main()

