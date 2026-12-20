"""Candidate flight calls from short narrow ridges over a stationary noise spectrum."""
from catalog import *
from scipy.signal import stft
from scipy.ndimage import gaussian_filter,maximum_filter,label,find_objects
from scipy.special import expit
import soundfile as sf
FLIGHT_TASKS=['t3-vocalization-count-total-mcq','t3-vocalization-presence-binary']
TOTAL='t3-vocalization-count-total-oe'
def relevant():
    return [r for t in [REF,TOTAL]+FLIGHT_TASKS for r in rows(t) if 'flight' in text_of(r).lower()]
def measures(y):
    hz,t,z=stft(y,16000,nperseg=384,noverlap=320,nfft=512)
    f=hz[45:254]
    mag=np.abs(z[45:254])**2
    db=10*np.log10(1+mag/np.maximum(np.median(mag,axis=1,keepdims=True),1e-13))
    level=db.mean(0)
    db-=np.maximum(0,level-4)*1.28
    sal=gaussian_filter(db,(.76,1.05))
    # Connect a descending or ascending contour across small time and pitch steps.
    region=maximum_filter(sal,size=(5,3))>8.5
    comp,num=label(region,np.ones((3,3)))
    cand=[]
    for j,(a,b) in enumerate(find_objects(comp),1):
        n=b.stop-b.start-2
        if n<6 or n>112:continue
        cols=np.arange(b.start+1,b.stop-1)
        patch=np.where(comp[a,b]==j,sal[a,b],-1.)[:,1:-1]
        ridge=patch.argmax(0)
        peak=patch[ridge,np.arange(n)]
        keep=peak>8.4
        pitch=f[ridge[keep]+a.start]
        if len(pitch)<6:continue
        # Width, roughness, direction changes and isolation give distinct evidence.
        m=float(np.median(pitch))
        span=float(np.ptp(pitch))
        rough=float(np.mean(abs(np.diff(pitch))))
        dur=n*.004
        wide=float(np.median(np.sum(patch[:,keep]>8.4,axis=0))*31.25)
        impulse=float(np.maximum(0,level[cols]-4.).mean())
        spread=float(np.mean(np.sum(sal[:,cols]>9,axis=0)))
        med=float(np.median(peak));hi=float(np.percentile(peak,90))
        when=float(t[cols].mean())
        value=(.65*(med-11)+.35*(hi-14))/1.65
        value+=min(1.,(dur-.040)/.05)-max(0,(dur-.195)/.055)
        value+=min(1.3,span/280)-max(0,(span-2050)/660)
        value-=max(0,(wide-335)/165)+max(0,(rough-130)/62)+max(0,(spread-12)/8)
        value-=max(0,(1850-m)/250)+.6*impulse
        if dur<.048 and span<110:value-=2.
        if spread>60 or rough>600 or m<1580:continue
        if when<.025 or t[-1]-when<.025:continue
        cand.append(dict(at=round(when,3),hz=round(m),span=round(span),len_ms=round(dur*1000),
            snr=round(med,1),width=round(wide),rough=round(rough),score=round(float(np.clip(value,-18,12)),2)))
    # Near-simultaneous components of the same call are counted once.
    best=[]
    for e in sorted(cand,key=lambda c:-c['score']):
        if e['score']< -3.5:continue
        if any(abs(e['at']-s['at'])<.095 for s in best):continue
        best.append(e)
    return dict(seconds=round(len(y)/16000,4),events=best)
def measure(path):
    y,sr=sf.read(locate(path),frames=480000,dtype='float32')
    assert sr==16000 and y.ndim==1
    return Path(path).stem,measures(y)
def test():
    # Grounding check in white noise. No benchmark answer used.
    rng=np.random.default_rng(2106)
    for snr in [-12,-6,0,6,None]:
        found=[];extra=[]
        for i in range(4):
            y=rng.normal(0,.025,16000*7).astype('f')
            truth=[]
            if snr is not None:
                for j,hz in enumerate([2500,7100,5500,4200,6300]):
                    time0=.5+1.4*j
                    length=[.075,.16,.05,.11,.095][j]
                    x=np.arange(int(16000*length))/16000
                    pulse=np.sin(2*np.pi*(hz*x+330*x**2/length))*np.hanning(len(x))**.4
                    pos=int(time0*16000)
                    y[pos:pos+len(x)]+=.025*10**(snr/20)*pulse/np.std(pulse)
                    truth.append(time0+length*.5)
            ev=[z['at'] for z in measures(y)['events'] if z['score']>=0]
            found.extend([any(abs(t-a)<.1 for a in ev) for t in truth])
            extra.append(sum(all(abs(t-a)>=.1 for t in truth) for a in ev))
        print('SNR',snr,'matches',sum(found),'/',len(found),'extra',sum(extra))
    for r in relevant()[:12]:
        f,b=measure(r['paths'][0])
        print(f[:6],b['seconds'],[(q['at'],q['hz'],q['score']) for q in b['events'][:4]])
def run():
    files=sorted({r['paths'][0] for r in relevant()})
    t0=time.time()
    dest=ROOT/'cache/flight'
    dest.mkdir(exist_ok=True)
    todo=[x for x in files if not (dest/(Path(x).stem+'.json')).exists()]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,(k,v) in enumerate(pool.map(measure,todo),1):
            save(dest/(k+'.json'),v,True)
            if i%200==0:print(i,'/',len(todo),round(time.time()-t0,2),'seconds',flush=True)
    save(S/'flight.json',{Path(k).stem:jread(dest/(Path(k).stem+'.json')) for k in files},True)
    print('done',len(files))
if __name__=='__main__':
    if 'run' in sys.argv:run()
    else:test()
