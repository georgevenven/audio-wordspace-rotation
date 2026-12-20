"""Approximate weighted SNR from an audio prefix. All computations are independent per recording."""
from common import *
from choices import task,freeze_jobs
import sys,math,re
sys.path.insert(0,str(OFFICIAL))
from beans_next.post_process.answers import question_options
import numpy as np
from scipy.signal import butter,sosfilt,resample_poly
from concurrent.futures import ThreadPoolExecutor
import soundfile as sf
RATE=48000
MCQ='t1-snr-mcq';REG='t1-snr-regression'
def peq(f,gain,bw):
    # Peaking equalizer, constant octave bandwidth, bilinear prewarping.
    w=2*np.pi*f/RATE;A=10**(gain/40)
    a=np.sin(w)*np.sinh(np.log(2)/2*bw*w/np.sin(w))
    return np.array([[1+a*A,-2*np.cos(w),1-a*A,1+a/A,-2*np.cos(w),1-a/A]])/(1+a/A)
def filt(n,hz,kind):return butter(n,hz,fs=RATE,btype=kind,output='sos')
SIGNAL=np.vstack([filt(1,220,'high')]*2+[filt(8,15500,'low')]*2+
                 [peq(f,g,w) for f,g,w in [(80,4,2.5),(800,3,2),(1600,-8,1),(3000,8,2.2),(8900,-14,1.4),(19000,5,.7)]])
NOISE=np.vstack((filt(1,6500,'high'),filt(2,9700,'low'),filt(4,9700,'low')))
def frames(x):
    return np.lib.stride_tricks.sliding_window_view(x,2400)[::1200]
def db(x):return 20*np.log10(np.maximum(1.e-12,x))
def levels(x):return db(np.sqrt(np.mean(np.square(frames(x)),axis=1)))
def use_range(noise):
    # Reject only edge fades. A quiet interval well inside the signal can be representative.
    n=len(noise);k=max(1,int(n*.2));mid=noise[k:-k]
    floor=np.percentile(mid,8)-4
    ok=np.flatnonzero(noise>floor)
    if len(ok)<3:return slice(1,-1)
    lo=max(1,min(k,int(ok[0])));hi=min(n-1,max(n-k,int(ok[-1])+1))
    return slice(lo,hi)
def measure(p):
    path=locate(p)
    with sf.SoundFile(path) as f:
        y=f.read(10*f.samplerate,dtype='float64',always_2d=True).mean(axis=1)
        if f.samplerate!=RATE:y=resample_poly(y,RATE,f.samplerate)
    y-=y.mean()
    a=sosfilt(SIGNAL,y);b=sosfilt(NOISE,y)
    noise=levels(b)+19.6;window=use_range(noise)
    rms=levels(a)[window];raw=levels(y)[window]
    peak=db(abs(frames(a)[window]).max())-3.01
    avg=db(abs(frames(y)[window]).max())-3.01
    noise=noise[window]
    # Silence and digital dropouts cannot define an acoustic noise floor.
    mid=np.percentile(noise,25)
    v=noise[noise>max(-125,mid-18)]
    if not len(v):v=np.array([peak])
    def diff(u,n):return int(round(float(np.clip(u-n,0,95))))
    return Path(p).stem,dict(weighted=diff(peak,v.min()),robust=diff(peak,np.percentile(v,8)),
        weighted_rms=diff(np.max(rms),v.min()),unweighted=diff(avg,np.percentile(raw,3)),
        simple=diff(np.max(rms),np.percentile(rms,5)),level_spread=diff(np.percentile(rms,99),np.percentile(rms,10)))
def bounds(text):
    a=[float(z) for z in re.findall(r'\d+(?:\.\d+)?',text)]
    if len(a)==2:return tuple(sorted(a))
    assert len(a)==1,text
    if '<' in text or '≤' in text:return (0.,a[0]-int('<' in text))
    assert '>' in text or '≥' in text,text
    return (a[0]+int('>' in text),100.)
def choose(v,opts):
    def loss(pair):
        a,b=pair
        return (max(0,a-v,v-b),abs(v-(a+b)/2))
    return min(opts,key=lambda key:loss(bounds(opts[key]))).upper()
def main():
    a=jread(D/(MCQ+'.json'));b=jread(D/(REG+'.json'));paths=sorted({x['paths'][0] for x in a+b})
    with ThreadPoolExecutor(max_workers=3) as pool:
        s=dict(pool.map(measure,paths))
    save(I/'snr_measures.json',s,True)
    pred={};jobs={}
    for r in a+b:
        v=s[Path(r['paths'][0]).stem];key=r['id']
        if r['task']==REG:pred[key]=v;continue
        opt=question_options(r);assert len(opt)==4
        pred[key]={k:choose(x,opt) for k,x in v.items()}
        obs=(f"An acoustic meter estimates {v['weighted']} dB using a weighted signal peak and minimum noise. "
             f"Using a robust noise floor gives {v['robust']} dB. Using short-window signal RMS gives {v['weighted_rms']} dB. "
             f"Unweighted peak-to-noise contrast is {v['unweighted']} dB. These are estimates from the first ten seconds or less.")
        q=r['question'].replace('<Audio><AudioHere></Audio>','').strip()
        jobs[key]=task(obs+'\n'+q+'\nAnswer with the single best option letter.',symbols='abcd',system='Estimate the acoustic signal-to-noise ratio in a nature recording. Prefer the weighted peak-to-noise estimate, allowing for transient peaks, fades and uncertain measurements. Select the closest range.')
    save(I/'snr_blind.json',pred,True)
    freeze_jobs(I/'runs/snr',jobs,['docs/snr.md','instruments/snr.py','instruments/snr_measures.json','instruments/snr_blind.json','data/'+MCQ+'.json','data/'+REG+'.json'])
    print(len(s),len(pred),len(jobs))
    print('unlabeled',np.percentile([x['weighted'] for x in s.values()],[1,5,25,50,75,95,99]))
if __name__=='__main__':main()
