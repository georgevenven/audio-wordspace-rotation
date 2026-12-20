"""Measure events and recurrence, with a separate last-layer-only path."""
from encode import *
from scipy.ndimage import gaussian_filter1d,binary_closing,label
from scipy.signal import find_peaks
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations

@lru_cache(maxsize=1)
def mel_f():
    import librosa
    return librosa.mel_frequencies(n_mels=130,fmin=20,fmax=16000)[1:-1]
def norm(a):
    return a/np.maximum(1e-8,np.linalg.norm(a,axis=-1,keepdims=True))
def activation(z):
    # Find a recurring low-variation state from which note transitions depart.
    x=norm(z)
    motion=np.linalg.norm(x-np.roll(x,2,0),axis=1)
    central=x@norm(x.mean(0))
    quality=central-.4*gaussian_filter1d(motion,4)
    floor=norm(x[quality>=np.quantile(quality,.8)].mean(0))
    activity=1.-x@floor
    return 10*np.log10(np.maximum(activity,.00001))
def power(m):
    # Pool several strong bins so a single bright decoder pixel cannot dominate a pulse.
    ok=(mel_f()>230)&(mel_f()<=7750)
    s=m[ok]
    h=np.partition(s,-8,axis=0)[-8:]
    return .45*h.max(axis=0)+.55*np.mean(h,axis=0)
def events(level):
    v=gaussian_filter1d(level,1.45)
    floor,peak=np.percentile(v,[7,99])
    spread=max(peak-floor,1e-4)
    a=np.clip((v-floor)/spread,0,1.2)
    # Fractional gate, with a lower bound relative to the loud end for mels.
    gate=max(.29,1.-37./spread)
    marks,num=label(binary_closing(a>gate,structure=np.ones(5),border_value=0))
    output=[]
    for tag in range(1,num+1):
        ix=np.flatnonzero(marks==tag)
        if len(ix)<5:continue
        b=ix[0];e=ix[-1]+1
        minima,_=find_peaks(-a[b:e],distance=17,prominence=.24)
        edges=[b,*[i for i in (minima+b).tolist() if b+6<=i<=e-6],e]
        for p,q in zip(edges,edges[1:]):
            if q-p<5 or a[p:q].max()<gate+.07:continue
            output.append((int(p),int(q)))
    if not output:
        i=int(np.argmax(a));output=[(max(i-4,0),min(len(a),i+5))]
    return v,a,output
def timbre(m,p,q):
    rows=mel_f()
    gated=(rows>230)&(rows<7800)
    f=rows[gated]
    # Suppress spectral floor and avoid committing to a precise F0.
    y=m[gated,p:q].copy()
    y=gaussian_filter1d(y,1,axis=0)
    y-=np.percentile(y,35,axis=0)
    prob=np.power(10.,np.clip((y-y.max(0))/10,-8,0))
    prob/=prob.sum(0)
    centers=f[prob.argmax(0)]
    peaks=[int(50*round(np.median(u)/50)) for u in np.array_split(centers,3)]
    centroid=int(50*round(np.median(f@prob)/50))
    concentration=int(round(100*np.median(np.partition(prob,-5,axis=0)[-5:].sum(0))))
    return dict(hz=peaks,center=centroid,clarity=concentration)

def similarity(x,selected,values):
    # The low-activity reference state helps suppress a voice-independent common component.
    quiet=values<=np.quantile(values,.25)
    x=norm(x)
    x=norm(x-x[quiet].mean(0))
    full=[];path=[];half=[]
    for p,q in selected:
        frames=x[p:q]
        w=values[p:q]+.02
        full.append(np.average(frames,axis=0,weights=w))
        path.append([a.mean(0) for a in np.array_split(frames,3)])
        early,late=np.array_split(frames,2)
        half.append(float(norm(early.mean(0))@norm(late.mean(0))))
    v=norm(np.asarray(full));u=norm(np.asarray(path))
    a=v@v.T
    b=np.einsum('itd,jtd->ij',u,u)/3
    return np.clip((.62*a+.38*b).astype('d'),-1,1),half
def evidence(z,measured=None,source='neural'):
    if source=='hidden':
        level=activation(z)
        signal=z
    elif source=='neural':
        level=power(measured);signal=z
    elif source=='spectrum':
        level=power(measured)
        signal=measured[(mel_f()>230)&(mel_f()<7800)].T
        signal=np.maximum(signal-np.percentile(signal,20,axis=0),0)
    else:raise ValueError(source)
    a,v,items=events(level)
    # Keep up to ten of the strongest sustained events, preserving their order.
    selected=sorted(sorted(items,key=lambda pair:-np.sum(v[slice(*pair)]**2))[:10])
    s,h=similarity(signal,selected,v)
    off=s[np.triu_indices(len(s),1)]
    if not len(off):off=np.ones(1)
    strongest=np.max(s-np.eye(len(s))*2,axis=1) if len(s)>1 else np.ones(1)
    metrics=dict(events=len(items),span=len(level)*5,active=round(100*sum(q-p for p,q in items)/len(v)),
        spread=round(float(np.quantile(a,.99)-np.quantile(a,.07)),2),
        half=round(float(np.median(h)),3),mean=round(float(off.mean()),3),
        quartiles=np.round(np.quantile(off,[.2,.5,.8]),3).tolist(),
        best=round(float(np.mean(strongest)),3),
        weak=round(float(np.min(strongest)),3),
        similarity=s.round(3).tolist())
    notes=[]
    for j,(p,q) in enumerate(selected):
        note=dict(t=int(p*5),length=int((q-p)*5),
            activity=int(np.round(v[p:q].max()*100)),within=round(float(h[j]),3))
        if measured is not None:
            note.update(timbre(measured,p,q))
            note['relative']=int(np.rint(np.max(a[p:q])-np.max(a)))
        notes.append(note)
    metrics['notes']=notes
    return metrics

def build(r):
    annotations={}
    for sec in MAXS[r['task']]:
        if sec and r['frames']<=32000:
            annotations['crop']=annotations['neural']
            continue
        p=path_for(r,sec)
        z=np.load(p)
        hidden=z['z'].astype('f')
        if sec:
            annotations['crop']=evidence(hidden,z['decoded'])
        else:
            annotations['neural']=evidence(hidden,z['decoded'])
            annotations['hidden']=evidence(hidden,None,'hidden')
            annotations['spectrum']=evidence(None,z['mel'],'spectrum')
    for name,x in annotations.items():
        frames=min(r['frames'],32000) if name=='crop' else r['frames']
        x['span']=round(1000*frames/r['rate'])
    return annotations
def pilot():
    rows=[r for i in [30,29] for r in jread(SUBSET/str(i)/'view.json')['rows'] if r['task']==FINCH]
    mel_f()
    allrows={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,(r,v) in enumerate(zip(rows,pool.map(build,rows),strict=True)):
            allrows[r['key']]=v
            if i<14:
                print(i,r['frames'],[round(v[m]['mean'],2) for m in ('neural','hidden','spectrum')],
                    [v[m]['events'] for m in ('neural','hidden','spectrum')],
                    'shape',v['neural']['quartiles'],[v['neural'][k] for k in ['weak','best','half']])
    for src in ('neural','hidden','spectrum','crop'):
        print(src,'medians and range (10,50,90)')
        for k in ['events','active','half','mean','best','weak']:
            print(k,np.round(np.quantile([v[src][k] for v in allrows.values()],[.1,.5,.9]),2))
    save(HOME/'echo-test.json',allrows,True)
def main():
    check(Z/'features.sha256')
    mel_f();start=time.monotonic()
    deps=[]
    for name in SETTINGS:
        rows=jread(Z/(name+'.json'))
        with ThreadPoolExecutor(max_workers=4) as pool:
            data={}
            for i,((k,r),a) in enumerate(zip(rows.items(),pool.map(build,rows.values()),strict=True)):
                data[k]=a
                if i%150==0:print(name,len(data),len(rows),round(time.monotonic()-start,1),'s',flush=True)
        dest=Z/(name+'-echo.json')
        if dest.exists():assert jread(dest)==data
        else:save(dest,data,True)
        deps.append(dest)
    freeze(Z/'echo.sha256',[*deps,Z/'features.sha256',Path(__file__),ROOT/'docs/zero-echo.md'])
if __name__=='__main__':
    if 'pilot' in sys.argv:pilot()
    else:main()
