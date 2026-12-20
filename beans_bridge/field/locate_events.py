"""Derived physical pulse trajectories from the motion of 5 ms final-layer states."""
from peak_check import *
from tones import generate
from scipy.ndimage import binary_closing,maximum_filter1d,label


def describe(hz,a,z,threshold,frames):
    keep=(hz>1050)&(hz<1880)
    f=hz[keep];reading=z[:,keep];raw=a[:,keep]
    candidate=reading.argmax(axis=1)
    order=np.arange(len(z))
    best=reading[order,candidate]
    p=f[candidate]
    fixed=raw[order,candidate]
    # Allow shadows across a single missing contour frame, while measuring simultaneous ridges separately.
    crest=reading==maximum_filter1d(reading,5,axis=1)
    distant=np.abs(f[None]-p[:,None])>120
    parallel=np.any((reading>threshold-.2)&crest&distant,axis=1)
    strong=(best>threshold)&(fixed>.015)
    group,n=label(binary_closing(strong,structure=np.ones(8)))
    ridges=[];total=np.zeros(len(z),bool)
    for j in range(1,n+1):
        ix=np.flatnonzero((group==j)&strong)
        if len(ix)<frames or best[ix].max()<threshold+.9:continue
        total[ix]=True
        parts=[int(round(np.median(p[q])/25)*25) for q in np.array_split(ix,3)]
        ridges.append(dict(start=round(.01*float(ix[0]),2),stop=round(.01*float(ix[-1]+1),2),
                      hz=parts,excess=round(float(best[ix].max()-threshold),1),
                      slope=round((parts[2]-parts[0])/max(.01,(ix[-1]-ix[0])*.01*2/3)),
                      simultaneous=round(.01*float(parallel[ix].sum()),2)))
    w=np.minimum(np.maximum(best-threshold,0),5)*total
    if w.sum()<1.e-6:w=np.ones_like(w)
    w=w/w.sum()
    return dict(duration=round(.01*float(total.sum()),3),events=len(ridges),
            parallel=round(.01*float((total&parallel).sum()),3),center=round(float(w@p)),
            spread=round(float(np.sqrt(w@(p-w@p)**2))),strength=round(float(np.max((best-threshold)*total)),2),
            ridges=ridges)


def events(x,hz):
    a,z=scores(x.astype('f'),hz)
    return {k:describe(hz,a,z,threshold,duration) for k,threshold,duration in
             [('measured',3.50,9),('sensitive',2.95,8),('specific',4.15,12)]}


def family(v):
    if not v['events']:return 'none'
    if v['parallel']>=.08:return 'duet'
    if v['events']>1:return 'multiple'
    return 'single'


def read_file(path):
    with np.load(path) as f:
        freq,keys,data=f['hz'],f['keys'],f['activation']
        return {str(k):events(x,freq) for k,x in zip(keys,data,strict=True)}


def check_samples(mode):
    samples=read_file(ROOT/('cache/field-'+mode+'.npz'))
    out={}
    for m in ['measured','sensitive','specific']:
        pred={k:family(x[m]) for k,x in samples.items()}
        if mode=='test':
            print('anonymous prefix',len(samples),m,Counter(pred.values()))
            continue
        cases=list(generate(0 if mode=='pilot' else 1,len(samples)))
        stats={}
        for name in ['none','single','multiple','duet']:
            stats[name]=dict(Counter(pred[k] for k,_,truth,_ in cases if truth==name))
        out[m]=stats
        print(mode,m,'accuracy',np.mean([pred[k]==y for k,_,y,_ in cases]),'outcomes',stats)
    return out


def corpus():
    check(FIELD/'activations.sha256')
    full=fileset('gibbon');out={}
    for p,h in jread(FIELD/'activations.json').items():
        assert hashfile(ROOT/p)==h
        data=read_file(ROOT/p)
        assert not out.keys()&data.keys()
        out.update(data)
        if len(out)%3000<650:print(len(out),flush=True)
    assert out.keys()==full.keys()
    d=FIELD/'observations.json'
    save(d,{k:out[k] for k in full},True)
    commit('observations',[d,FIELD/'activations.sha256',FIELD/'methods.sha256',Path(__file__),FIELD/'peak_check.py'])


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='corpus':corpus()
    else:
        results=check_samples(mode)
        if mode=='holdout':
            dest=FIELD/'pulse-check.json'
            save(dest,results)
            freeze(FIELD/'methods.sha256',[dest,Path(__file__),FIELD/'peak_check.py',FIELD/'tones.py',
                FIELD/'neural.py',ROOT/'ridges/dictionary.sha256',ROOT/'docs/field.md',ROOT/'docs/pulses.md'])
