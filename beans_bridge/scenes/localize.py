"""Combine class evidence from local scores, prototype matches, derivatives and masks.
Each species is measured independently. No other option or recording enters its trace.
"""
from catalog import *
from perch import pattern,head
from scipy.ndimage import gaussian_filter1d
from scipy.special import expit
from scipy.signal import find_peaks

CACHE=ROOT/'cache'
FREQ=np.load(CACHE/'attribute/freq.npy')
MASK_HZ=np.array([450,1050,1750,2500,3300,4200,5300,6600,8250])
DT=.04

def normalized(x):
    x=np.maximum(0,x)
    return x/np.maximum(x.max(axis=-1,keepdims=True),1e-7)
def relative(x,scale):
    return np.exp(np.clip((x-x.max(-1,keepdims=True))/scale,-15.,0))
def smooth(v,s):
    return gaussian_filter1d(v,s,axis=-1,mode='nearest')
def timegrid(seconds):
    return (np.arange(int(np.ceil(seconds/DT-1.e-8)))+.5)*DT
def pad_record(x,cut):
    keep=x[:,:cut]
    if keep.shape[1]==cut:return keep
    return np.pad(keep,((0,0),(0,cut-keep.shape[1])),mode='edge')

def results(grid,trace):
    # Merge notes separated by less than 200 ms into phrases.
    peak=trace.max()
    level=min(.48*peak,.3*peak+.4*np.quantile(trace,.18))
    high=np.flatnonzero(trace>level)
    if not len(high):high=np.array([np.argmax(trace)])
    bunches=np.split(high,np.flatnonzero(np.diff(high)>6)+1)
    events=[]
    for a in bunches:
        h=trace[a]
        if (h.max()<.44*peak or len(a)==1) and h.max()<.96*peak:continue
        t1=max(0.,grid[a[0]]-DT/2)
        t2=grid[a[-1]]+DT/2
        events.append([round(float(x),3) for x in (t1,t2,h.max(),h.sum()*DT)])
    assert len(events)>0
    return events

def band(row):
    curve=smooth(row,.8)
    curve=np.maximum(0,curve-.18*np.quantile(curve,.5))**1.28
    curve[(FREQ<180)|(FREQ>10500)]=0
    if curve.sum()<1.e-9:curve[(FREQ>300)&(FREQ<7500)]=1
    cumulative=(curve.cumsum()-.5*curve)/curve.sum()
    vals=np.interp([.06,.18,.5,.82,.94],cumulative,FREQ)
    mode=FREQ[curve.argmax()]
    return [int(round(f/10)*10) for f in [*vals,mode]]

def load(f,where):
    with np.load(CACHE/where/(f+'.npz')) as d:return {k:d[k] for k in d.files}
def localize(f,metadata,h):
    a=load(f,'attribute')
    ids=a['ids']
    names=list(metadata['scores'])
    assert np.array_equal(ids,[birds[n] for n in names])
    k=len(ids)
    sec=float(a['seconds'])
    t=timegrid(sec)
    duration=len(t)
    w=a['starts']
    d=load(f,'t3')
    assert np.array_equal(w,d['offsets']/32000)
    z,bias=pattern(d['z'],h,ids)
    logit=d['l'][:,ids]
    spatial=z.max(2).sum(-1)+bias
    assert np.max(abs(z.max((1,2)).sum(-1)+bias-logit))<.04
    act=np.full((k,duration),-100.)
    contribution=np.zeros((k,duration,64),dtype='f')
    mass=np.zeros(duration,dtype='f')
    # Downweight ambiguous edges of overlapped windows.
    weights=relative(logit.T,2.6).T
    for j,start in enumerate(w):
        lo=int(np.ceil(start/DT-1.e-8));hi=min(duration,lo+125);n=hi-lo
        if n<=0:continue
        pos=(np.arange(n)+.5)*DT
        edge=.24+.76*np.minimum(1,np.minimum(pos,5-pos)/.5)
        # First stride is two 10 ms frames. The final grid operates at 320 ms.
        p=spatial[j].T
        evidence=np.array([np.interp(pos,np.arange(16)*.32+.15,x) for x in p])
        act[:,lo:hi]=np.maximum(act[:,lo:hi],.84*evidence+.16*logit[j,:,None])
        grad=a['mat'][j,:,:n].astype('f')
        rise=a['exc'][j,:n].astype('f')
        raw=grad*(.2+np.minimum(3,rise/.22)**1.75)
        raw/=np.maximum(raw.sum((1,2),keepdims=True),1e-6)
        contribution[:,lo:hi]+=raw*weights[j,:,None,None]*edge[None,:,None]
        mass[lo:hi]+=edge
    assert np.all(mass>0)
    contribution/=mass[None,:,None]
    loc=relative(act,2.4)
    power=smooth(contribution.sum(2),1.35)
    # Conditional class evidence in short segments and in ordinary 3 s windows.
    bi=BI[[INDEX[n] for n in names]]
    keep=bi>=0
    def series(which):
        obj=load(f,'bn_'+which)
        return np.array([np.interp(t,obj['centers'],s) for s in obj['l'][:,bi].astype('f').T])
    bn=.6*series('local')+.4*series('main')
    crop=relative(bn,2.5)
    crop[~keep]=loc[~keep]
    # Time holes in three-second windows. Frequency holes give independent bands.
    pattern_t=np.zeros((k,duration))
    band_weight=np.ones((k,len(FREQ)))
    use_masks=bool(metadata.get('masks',False))
    if use_masks:
        item=load(f,'occlude')
        raw=item['raw'][:,bi].T
        diff=item['delta'][:,:,bi].astype('f').transpose(2,0,1)
        u=relative(raw,2.2)
        for j,start in enumerate(item['positions']):
            pos=t-start
            if sec<3:
                ix=np.arange(9)
                sub=np.minimum(duration-1,(((ix+.5)/3%sec)/DT).astype(int))
                for k0,hole in enumerate(sub):
                    peak=np.exp(-.5*((np.arange(duration)-hole)/3.4)**2)
                    pattern_t=np.maximum(pattern_t,peak[None]*np.maximum(diff[:,j,k0+9],0)[:,None])
                continue
            where=(pos>=0)&(pos<3)
            val=np.maximum(0,diff[:,j,9:])*u[:,j,None]
            interp=np.array([np.interp(pos[where],(np.arange(9)+.5)/3,m) for m in val])
            pattern_t[:,where]=np.maximum(pattern_t[:,where],interp)
        freq_loss=(np.maximum(diff[:,:,:9],0)*u[:,:,None]).sum(1)
        band_weight+=2.3*np.array([np.interp(FREQ,MASK_HZ,m) for m in normalized(freq_loss)])
        band_weight[~keep]=1
    occ=normalized(pattern_t)
    missing=(pattern_t.max(1)<.3)|(~keep)
    occ[missing]=crop[missing]
    edgefocus=normalized(power**.7*(.14+.86*loc))
    alignment=normalized(.38*edgefocus+.27*loc+.19*crop+.16*occ)
    trace=normalized(smooth(alignment**2,1.05))
    # Measure frequency on the response surface in periods of strong localized support.
    resp=(contribution*(.05+.95*trace[:,:,None])).sum(1)
    freq=resp*band_weight
    result={}
    for i,name in enumerate(names):
        events=results(t,trace[i])
        onset=events[0][0]
        interval=max(events,key=lambda e:e[3])
        apex=round(float(t[trace[i].argmax()]),3)
        pulses=find_peaks(np.pad(trace[i],1),height=.35,distance=5,prominence=.16)[0]
        centroid=float(np.average(t,weights=trace[i]**2+1e-6))
        result[name]=dict(
            score=metadata['scores'][name],events=events,freq=band(freq[i]),grad_freq=band(resp[i]),
            onset=onset,time_peak=apex,mid=round(centroid,3),longest=round(max(e[1]-e[0] for e in events),3),
            active=round(sum(e[1]-e[0] for e in events),3),pulses=int(len(pulses)),
            occ_sec=round(float(t[occ[i].argmax()]),3),perch_sec=round(float(t[loc[i].argmax()]),3),
            bird_sec=round(float(t[crop[i].argmax()]),3),main=interval[:2])
    traces=dict(times=t.astype('f'),trace=trace.astype('f2'),prototype=loc.astype('f2'),bird=crop.astype('f2'),
        holes=occ.astype('f2'),grad=normalized(power).astype('f2'),freq=freq.astype('f'),ids=ids)
    return dict(open=metadata['open'],seconds=round(sec,4),masks=use_masks,measure=result),traces

def run(limit):
    h=head()
    full=(S/'catalog.json').exists()
    catalog=jread(S/('catalog.json' if full else 'primary.json'))
    masks={stem(r) for task in T3+[OVER,REF] for r in rows(task)}
    todo=[]
    out=CACHE/'eventmap'
    out.mkdir(exist_ok=True)
    for f,x in catalog.items():
        if (out/(f+'.json')).exists():continue
        if not (CACHE/'attribute'/(f+'.npz')).exists():continue
        if f in masks and not (CACHE/'occlude'/(f+'.npz')).exists():continue
        x['masks']=f in masks
        todo.append(f)
    def process(f):
        r,arrays=localize(f,catalog[f],h)
        with (out/(f+'.npz')).open('wb') as fp:np.savez(fp,**arrays)
        save(out/(f+'.json'),r,True)
    start=time.time()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,_ in enumerate(pool.map(process,todo[:limit]),1):
            if i%100==0:print(i,'of',len(todo),round(time.time()-start,1),'seconds',flush=True)
    print('available',len(list(out.glob('*.json'))),'of',len(catalog),flush=True)
if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else None)
