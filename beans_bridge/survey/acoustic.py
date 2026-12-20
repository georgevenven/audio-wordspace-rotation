"""Measure narrowband events and their modulation independently of species keys."""
from common import *
from encode import signals,signal_id,SUBSET
from collect import A
import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter,maximum_filter1d,gaussian_filter1d,median_filter
from scipy.fft import rfft,rfftfreq,next_fast_len
from concurrent.futures import ThreadPoolExecutor
import time

TASKS=['hiceas','humbugdb','watkins']
CACHE=SUBSET.parent/'acoustic'
SIG=H(''.join(hashfile(f) for f in [Path(__file__),A/'encode.py',A/'collect.py']))


def power(x,sr,n,h,fft):
    a=np.pad(x,(0,max(n-len(x),0)))
    f,t,z=signal.stft(a,sr,nperseg=n,noverlap=n-h,nfft=fft,boundary=None,padded=False)
    p=abs(z)**2
    return f,t,p


def db(x):
    eps=max(float(x.max())*1.e-9,1.e-20)
    return 10*np.log10(np.maximum(x,0.)+eps)


def undersea(x,sr):
    # Common-time and persistent spectral nuisance estimates. Search broadly, without selecting a call band.
    y=signal.resample_poly(x,4800,sr)
    y=y/np.maximum(1.e-8,abs(y).max())
    f,t,p=power(y,4800,1200,240,2400)
    ok=(f>=80)&(f<=2250)
    f,p=f[ok],p[ok]
    baseline=np.median(p,axis=1,keepdims=True)
    q=db(p)-db(baseline+p.max()*1.e-9)
    q-=np.median(q,axis=0,keepdims=True)
    q=np.clip(q,-6,26)
    # Normalize against neighboring frequencies to reject clicks and broad changes.
    a=uniform_filter(q,size=(4,1))
    floor=uniform_filter(a,size=(81,1))
    rise=a-.68*floor
    persist=maximum_filter1d(rise,size=9,axis=0)
    coherent=uniform_filter(rise,size=(1,9),mode='constant')
    loose=uniform_filter(persist,size=(1,22),mode='constant')
    score=.58*coherent+.42*loose
    # Rank local maxima and carry a slow estimate of the amplitude modulation of each event.
    values=[]
    work=score.copy()
    for _ in range(12):
        idx=np.unravel_index(work.argmax(),work.shape)
        i,j=idx
        a0,b0=max(0,j-12),min(len(t),j+13)
        track=persist[i]
        region=track[a0:b0]
        thr=max(5,float(region.mean())*.6)
        hit=np.convolve(track>=thr,np.ones(7),mode='same')>=3
        left=right=j
        while left>0 and hit[left-1]:left-=1
        while right+1<len(t) and hit[right+1]:right+=1
        duration=round(.05*(right+1-left)+.2,2)
        freq=float(f[i])
        start=max(0,round((t[j]-.75)*4800));stop=min(len(y),round((t[j]+.75)*4800))
        chunk=y[start:stop]
        fft=next_fast_len(len(chunk))
        mag=abs(rfft(chunk*np.hanning(len(chunk)),fft))**2
        fx=rfftfreq(fft,1/4800)
        # Search total power in narrow sidebands offset by between 25 and 300 Hz.
        spectrum=db(mag)
        spectral=spectrum-gaussian_filter1d(spectrum,34)
        shifts=np.arange(25,301)
        curve=np.interp(freq+shifts,fx,spectral)+np.interp(freq-shifts,fx,spectral)
        curve=gaussian_filter1d(curve,2)
        best=int(shifts[curve.argmax()])
        # Floats are rounded only when forming the measurement table.
        values.append([int(round(freq)),round(float(t[j]),3),duration,round(float(work[idx]),2),
            round(float(coherent[idx]),2),round(float(loose[idx]),2),best,round(float(curve.max()),2)])
        work[abs(f-freq)<30]=-1.e3
    return dict(lines=values)


def insects(x,sr):
    y=signal.resample_poly(x,8000,sr)
    y=y/max(1.e-8,float(abs(y).max()))
    f,t,p=power(y,8000,640,160,1600)
    strength=db(p)
    nearby=uniform_filter(strength,size=(29,1))
    rise=np.clip(strength-nearby,0,38)
    bins=np.arange(49,201)
    second=maximum_filter1d(rise,size=5,axis=0)[2*bins]
    third=maximum_filter1d(rise,size=7,axis=0)[3*bins]
    first=rise[bins]
    harmonic=first+.5*second+.25*third
    avg=uniform_filter(maximum_filter1d(harmonic,size=5,axis=0),size=(1,min(len(t),10)))
    q=.65*avg+.35*harmonic
    # Each observation is a short section of a locally smooth track.
    curves=[]
    remain=q.copy()
    for _ in range(6):
        i,j=np.unravel_index(remain.argmax(),remain.shape)
        a,b=max(0,j-6),min(len(t),j+7)
        vals=np.maximum(0,harmonic[i,a:b]-8)
        band=abs(bins-bins[i])<=5
        close=q[band,a:b].argmax(0)
        track=f[bins[band]][close]
        steps=abs(np.diff(track))
        duration=.02*int(np.count_nonzero(q[i]>max(13,.75*q[i,j])))+.06
        curves.append([int(round(f[bins[i]])),round(float(t[j]),3),round(float(duration),2),
                    round(float(q[i,j]),2),*[round(float(z[i,a:b].mean()),2) for z in [first,second,third]],
                    round(float(np.std(track)),1),round(float(steps.mean()),1) if len(steps) else 0.])
        remain[abs(bins-bins[i])<9]=-1000
    return dict(lines=curves)


def marine(x,sr):
    # Identify short high-frequency clicks as well as longer low-frequency moans.
    n=int(np.clip(round(sr*.05),24,8192))
    f,t,p=power(x,sr,n,max(1,n//4),next_fast_len(n))
    if not np.any(p):return dict(tones=[],rhythm=[],distribution=[],length=round(len(x)/sr,3))
    band=f>=min(16,sr*.04)
    f,p=f[band],p[band]
    total=p.sum(0)
    y=p.sum(1)
    q=np.interp([.05,.25,.50,.75,.95],y.cumsum()/max(1.e-18,y.sum()),f)
    # A per-band peak prominence is resistant to stationary engine noise.
    dynamic=db(p)-db(np.mean(p,axis=1,keepdims=True))
    active=db(p)+.72*np.clip(dynamic,-14,24)
    best=active.argmax(0)
    strength=active.max(0)
    strongest=np.argsort(-strength,kind='stable')
    select=[]
    for j in strongest:
        if len(select)>=4:break
        if all(abs(t[j]-t[h])>.15 for h in select):select.append(j)
    compact=[]
    for j in sorted(select):
        section=best[max(0,j-4):j+5]
        seq=[int(round(np.median(f[part]))) for part in np.array_split(section,min(3,len(section)))]
        compact.append([round(float(t[j]),3),seq,round(float(p[best[j],j]/max(1.e-16,total[j])),2)])
    span=max(1,round(sr*.001))
    length=len(x)//span
    short=np.pad(x,(0,max(0,span-len(x))))[:max(1,length)*span].reshape(-1,span)
    energy=(short**2).mean(1)
    peaks=signal.find_peaks(db(energy),prominence=8,distance=4)[0]
    peaks=peaks[energy[peaks]>np.quantile(energy,.90)]
    separation=np.diff(peaks)*span/sr
    rhythm=np.percentile(separation,[25,50,75]).round(4).tolist() if len(separation) else []
    return dict(tones=compact,rhythm=rhythm,distribution=np.rint(q).astype(int).tolist(),length=round(len(x)/sr,3),
                peaks=len(peaks),tonal=round(float(np.median(p.max(0)/(total+1.e-18))),3))


def compute(data):
    task,(x,sr)=data
    return {'hiceas':undersea,'humbugdb':insects,'watkins':marine}[task](x,sr)


def process():
    from zero.collect_release import digest
    CACHE.mkdir(exist_ok=True)
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for path in sorted(SUBSET.glob('*/view.json'),key=lambda p:-int(p.parent.name)):
            record=jread(path)
            target=CACHE/f'part-{int(path.parent.name):02d}.json'
            rows=[r for r in record['rows'] if r['task'] in TASKS]
            row_for={signal_id(r):r for r in rows}
            need={k:r['key'] for k,r in row_for.items()}
            if target.exists():
                old=jread(target)
                assert old['sig']==SIG and old['source']==record['waveforms'] and list(old['items'])==list(need)
                continue
            assert digest(path.parent/'waveforms.npz')==record['waveforms']
            data=zip([r['task'] for r in row_for.values()],signals(path.parent,need),strict=True)
            result=dict(zip(need,pool.map(compute,data),strict=True))
            save(target,dict(items=result,sig=SIG,source=record['waveforms']),True)
            print(path.parent.name,len(result),round(time.monotonic()-start,1),'seconds',flush=True)


if __name__=='__main__':
    process()
