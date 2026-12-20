"""Detect same waveforms and adjacent segments. Keep only verification measures, never a class label."""
from corpus import *
import sys,time
from collections import defaultdict
import soundfile as sf
from scipy.signal import resample_poly,correlate


def connected(groups,n):
    parent=np.arange(n)
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    for ids in groups.values():
        if len(ids)<2:continue
        a=find(ids[0])
        for i in ids[1:]:
            b=find(i)
            if a==b:continue
            if a>b:a,b=b,a
            parent[b]=a
    return np.array([find(i) for i in range(n)])


def signature(x,col):
    y=x[...,col].astype('f')
    y-=y.mean(-1,keepdims=True)
    norm=np.linalg.norm(y,axis=-1,keepdims=True)
    return y/np.maximum(norm,1.e-10)


def centered(v):
    y=v.astype(float);y-=y.mean()
    return y/max(np.linalg.norm(y),1.e-12)


def check_pair(x,y,rate):
    radius=8
    a=centered(x)
    b=centered(y)
    # Very short latencies only. Recompute both normalizations after cropping.
    correlations=correlate(a,b[radius:-radius],mode='valid',method='fft')
    lag=int(np.argmax(correlations))-radius
    if lag>0:a,b=a[lag:],b[:-lag]
    if lag<0:a,b=a[:lag],b[-lag:]
    c=float(centered(a)@centered(b))
    low_a,low_b=resample_poly(np.stack([a,b]),1,2,axis=1)
    cl=float(centered(low_a)@centered(low_b))
    return c,cl,lag


def to_zero(name,p):
    f=locate(p)
    assert hashfile(f)==f.stem
    _,rate,length,_=SETS[name]
    y,s=sf.read(f,dtype='float32')
    assert s==32000 and y.ndim==1
    v=resample_poly(y,rate,s)
    assert v.shape==(length,)
    return v


def roundtrip(a,rate):
    d=resample_poly(a,32000,rate,axis=1)
    d/=np.maximum(1.e-10,np.max(abs(d),axis=1,keepdims=True))
    return resample_poly(np.rint(d*31000).astype('f')/31000.,rate,32000,axis=1)


def partial_matches(targets,bank,rate):
    """Check windows sharing a half even in the absence of a whole-clip match."""
    length=bank.shape[1]//2
    test=targets.reshape(-1,length)
    source=bank.reshape(-1,length)
    select=np.random.default_rng(41644).choice(np.arange(32,length-32),384,replace=False)
    lookup=signature(source,select)
    held=set()
    for start in range(0,len(test),32):
        block=test[start:start+32]
        similarity=signature(block,select)@lookup.T
        candidates=np.argpartition(similarity,-6,axis=1)[:,-6:]
        for row,x in enumerate(block):
            for ix in candidates[row]:
                if similarity[row,ix]<.75:continue
                c,low,lag=check_pair(x,source[ix],rate)
                if c>=.92 and low>=.95:held.add(int(ix//2))
    return held


def run(name,partial):
    start=time.monotonic()
    task,rate,length,n=SETS[name]
    bank=np.empty((n,length),'f')
    keys=[]
    for items,x in batches(name,partial):
        start_at=len(keys)
        keys+=items
        bank[start_at:len(keys)]=x
    n=len(keys)
    assert n==len(set(keys))
    bank=bank[:n]
    groups=defaultdict(list)
    halves={}
    silent=0
    for i,x in enumerate(bank):
        halves[i]=[]
        for half in np.split(x,2):
            if np.max(half)==np.min(half):silent+=1;continue
            digest=H(half.tobytes())
            groups[digest].append(i)
            halves[i].append(digest)
    components=connected(groups,n)
    distribution=Counter(components.tolist())
    print(name,n,'windows, repeated nonconstant halves',sum(len(v)>1 for v in groups.values()),
         'components',len(distribution),'largest',distribution.most_common(4),'flat halves',silent,flush=True)

    paths=queries(name)
    files=sorted(paths)
    targets=np.stack([to_zero(name,p) for p in files])
    valid=np.array([i for i,h in halves.items() if len(h)==2])
    rng=np.random.default_rng(39901)
    known=rng.choice(valid,80,replace=False)
    target=np.concatenate([targets,roundtrip(bank[known],rate)])
    # Shortlist on the waveform plus an independent subset of low-passed samples.
    index=np.sort(rng.choice(np.arange(30,length-30),512,replace=False))
    cols=np.sort(rng.choice(np.arange(16,length//8-16),512,replace=False))
    query_direct=signature(target,index)
    query_slow=signature(resample_poly(target,1,8,axis=1),cols)
    shortlist=np.zeros((len(target),n),'f')
    for start_at in range(0,n,128):
        x=bank[start_at:start_at+128]
        a=signature(x,index)
        b=signature(resample_poly(x,1,8,axis=1),cols)
        shortlist[:,start_at:start_at+len(x)]=np.maximum(query_direct@a.T,query_slow@b.T)
    best_indices=np.argsort(-shortlist,axis=1)[:,:6]
    matched=set();lax=set();sensitivity=[]
    comparisons={};fail=[]
    for i,(wave,ix) in enumerate(zip(target,best_indices,strict=True)):
        options=[]
        for k in ix:
            c,low,lag=check_pair(wave,bank[k],rate)
            options.append((min(c,low),float(c),float(low),lag,int(k)))
        _,corr,lowcorr,lag,top=max(options)
        confident=corr>=.98 and lowcorr>=.98
        if i>=len(files):
            expected=known[i-len(files)]
            c,low,_=check_pair(wave,bank[expected],rate)
            sensitivity.append([confident,expected in ix,top==expected,c,low,corr,lowcorr])
            if not confident:fail.append([float(c),float(low),float(corr),float(lowcorr)])
            continue
        p=files[i]
        partners=[k for _,c,low,_,k in options if c>=.98 and low>=.98]
        matched.update(partners)
        lax.update(k for _,c,low,_,k in options if c>=.92 and low>=.95)
        comparisons[Path(p).stem]=dict(roles=sorted(paths[p]),nearest=keys[top],strong=[keys[k] for k in partners],
                           correlation=corr,lowpass_correlation=lowcorr,lag=lag,confident=confident)
    checks=np.array(sensitivity,float)
    summary=dict(full_matches=len(matched),near_matches=len(lax),windows=n,unique_halves=len(groups),
            repeating_halves=sum(len(v)>1 for v in groups.values()),silent_halves=silent,components=len(distribution),
            largest=sorted(distribution.values(),reverse=True)[:12],role_counts={})
    for role in ['support','query','background','any']:
        items=[v for v in comparisons.values() if role=='any' or role in v['roles']]
        scores=[v['correlation'] for v in items]
        info=dict(n=len(items),confident=sum(v['confident'] for v in items),
                  near=sum(v['correlation']>=.92 and v['lowpass_correlation']>=.95 for v in items),
                  quantiles=np.quantile(scores,[0,.10,.25,.5,.75,.90,1]).tolist())
        print(name,role,info['confident'],'/',len(items),'near',info['near'],'corr',np.round(info['quantiles'],4))
        summary['role_counts'][role]=info
    summary['roundtrip']=dict(n=len(known),strong=int(checks[:,0].sum()),includes_key=int(checks[:,1].sum()),
           recovered=int(checks[:,2].sum()),min_corr=float(checks[:,3].min()),min_low_corr=float(checks[:,4].min()),fail=fail)
    partial_hits=partial_matches(targets,bank,rate)
    adjacent={j for i in lax for half in halves[i] for j in groups[half]}|lax
    summary['direct_half_matches']=len(partial_hits)
    summary['additional_half_matches']=len(partial_hits-adjacent)
    adjacent|=partial_hits
    affected=set(components[list(adjacent)])
    broader=[i for i in range(n) if components[i] in affected]
    summary['shared_or_adjacent']=len(adjacent)
    summary['connected_to_any']=len(broader)
    print(name,'positive controls',summary['roundtrip']['strong'],'/',len(known),'adjacent',len(adjacent),
        'in connected components',len(broader),'elapsed s',round(time.monotonic()-start,1))
    out={k:dict(matched=i in matched,near=i in lax,adjacent=i in adjacent,component=keys[components[i]],
        related=bool(components[i] in affected)) for i,k in enumerate(keys)}
    report=dict(summary=summary,inputs=comparisons,queries=out)
    if partial:save(ROOT/('cache/overlap-'+name+'-test.json'),report,True);return
    dest=J/(name+'.json')
    save(dest,report,True)
    freeze(J/(name+'.sha256'),[Path(__file__),J/'corpus.py',Z/'release.sha256',D/(T4[name]+'.json'),dest,ROOT/'docs/overlap.md'])


if __name__=='__main__':
    for name in SETS:run(name,3 if 'check' in sys.argv else 0)
