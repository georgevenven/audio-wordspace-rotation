"""Measure the response of a frozen encoder to single-bin interventions on fabricated log-mel fields.
No waveform enters the readout, including normalization. No classes, task options, or natural examples."""
from song import *
from scipy.ndimage import gaussian_filter1d
from scipy.linalg import hadamard

def make_instruments(net,mode,seed=96005):
    rng=np.random.default_rng(seed)
    # One synthetic clip has 32 equal-duration bursts with randomized positions, per encoder band.
    # Probe the four band-local token grids independently, using different permutations.
    w=28
    nc=32*w
    records=[]
    for e in range(12):
        level=[-44,-55,-68][e%3]
        span=[24.,33.,42.,50.][e//3]
        base=rng.normal(0,2.,(128,nc)).astype('f')
        base+=level+rng.normal(0,4,(128,1))
        base[102:]-=18
        idx=np.stack([rng.permutation(32) for _ in range(4)])
        perturb=np.zeros_like(base).reshape(4,32,32,w)
        step=np.clip(np.minimum(np.arange(w),np.arange(w)[::-1])-3,0,4)/4.
        for b in range(4):
            for t,ch in enumerate(idx[b]):
                if mode=='lamp':perturb[b,ch,t]=step*span
                elif mode=='stripes':perturb[b,:,t]=hadamard(32)[ch,:,None]*step[None,:]*(span/3)
                else:raise ValueError(mode)
        records.append((base,perturb.reshape(128,nc),idx,span))
    traces=[]; centres=[];patterns=[]
    for start in range(0,len(records),3):
        mini=records[start:start+3]
        probes=np.stack([x+v*f for x,v,_,_ in mini for f in ([0.,1.] if mode=='lamp' else [-1.,1.])])
        z=embed(net,probes,decoder=False)
        z=z.reshape(len(mini),2,32,w,4,384)[:,:,:,w//2-4:w//2+4].mean(3).transpose(0,1,3,2,4)
        for (x,v,idx,span),h in zip(mini,z):
            dh=h[1]-h[0]
            dh=dh[np.arange(4)[:,None],np.argsort(idx,axis=1)]
            if mode=='stripes':dh=(hadamard(32).T@dh)/32/(2*span/3)
            else:dh=dh/span
            centres.append(h[0].mean(axis=1) if mode=='lamp' else h.mean(axis=(0,2)))
            traces.append(dh);patterns.append(x.mean(axis=1).reshape(4,32))
    return dict(D=np.mean(traces,axis=0).astype('f'),c=np.mean(centres,axis=0),b=np.mean(patterns,axis=0))
def dual(d,ratio=.01):
    # Analytic dual basis of the 32 measured directions. Damping is set by a fraction of
    # the average squared norm. This is an inverse of an instrument response, not a data fit.
    gram=d@d.transpose(0,2,1)
    eye=np.eye(32,dtype='f')[None]
    return d.transpose(0,2,1)@np.linalg.inv(gram+np.trace(gram,axis1=1,axis2=2)[:,None,None]/32*ratio*eye)
def project(x,inst,ratio=.01):
    h=np.asarray(x,dtype='f').transpose(1,0,2)
    dif=h-inst['c'][:,None,:]
    u=dif@dual(inst['D'],ratio)+inst['b'][:,None,:]
    return u.transpose(0,2,1).reshape(128,-1)
def synth(n=24):
    rng=np.random.default_rng(89401)
    t=np.arange(48000)/16000
    ys=[]
    for i in range(n):
        env=np.zeros_like(t)
        signal=np.zeros_like(t)
        for start in [.18,1.22,2.20]:
            duration=rng.uniform(.15,.72)
            pitch=rng.uniform(160,1500);mult=rng.uniform(-.6,.55)
            u=np.clip((t-start)/duration,0,1)
            f=pitch*2**(mult*(u-.45)+.07*np.sin(2*np.pi*u))
            phase=2*np.pi*np.cumsum(f)/16000
            e=np.clip(np.minimum(u,1-u)*10,0,1)
            if i%3==1:e*=.7+.3*np.cos(2*np.pi*28*t)
            n_harm=rng.integers(1,10)
            tone=sum(np.sin(k*phase+rng.normal())*rng.uniform(.2,1) for k in range(1,n_harm+1) if k*f.max()<7600)
            signal+=e*tone
            env+=e
        ys.append(signal+rng.normal(size=len(t))*10**rng.uniform(-3,-.7))
    return spec(np.stack(ys).astype('f'),16000)
def evaluate(net,bank):
    xs=synth()
    scores={}
    for start in range(0,len(xs),6):
        x=xs[start:start+6];z,dec=embed(net,x)
        for a,h,r in zip(x,z,dec):
            choices={'decoder':r,**{k:project(h,v) for k,v in bank.items()}}
            for name,y in choices.items():
                a1,b1=a[:96,3:-3],y[:96,3:-3]
                a1=gaussian_filter1d(a1,1,axis=1)
                b1=gaussian_filter1d(b1,1,axis=1)
                mask=a1.max(0)>-22
                err=abs(a1.argmax(0)[mask]-b1.argmax(0)[mask])
                env=np.corrcoef(a1.max(0),b1.max(0))[0,1]
                now=[np.corrcoef(a1.flat,b1.flat)[0,1],env,(err<=2).mean(),np.median(err),np.mean(abs(a1-b1)),np.std(b1)]
                scores.setdefault(name,[]).append(now)
    d={k:np.mean(v,axis=0).tolist() for k,v in scores.items()}
    save(I/'synthetic.json',dict(n=len(xs),metrics=['all_cell_r','max_envelope_r','loud_peak_within_2_bins','median_loud_peak_error','mae_db','std_db'],values=d))
    for k,v in d.items():print(k,np.round(v,3))
if __name__=='__main__':
    net=setup()
    bank={}
    for mode in ['lamp','stripes']:
        x=make_instruments(net,mode);bank[mode]=x
        np.savez(I/(mode+'.npz'),**x)
        print(mode,'condition per patch',np.linalg.cond(x['D']))
    evaluate(net,bank)
