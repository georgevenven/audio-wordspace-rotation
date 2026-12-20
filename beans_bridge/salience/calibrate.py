"""Calibrate sustained tonal evidence against a stationary version of that recording."""
from ridges import *
def measure(stem):
    waves=np.load(DEST/(stem+'.npy'))
    t,p,v,s,a,f=evidence(waves[0])
    null=evidence(waves[2])[2]
    # A high quantile of the strongest path on the matched noise floor. Pool a few bins for continuity.
    threshold=max(3.5,np.quantile(null,.995))
    strong=v>threshold
    neighbors=np.abs(f[:,None]-p[None])>95.
    second=np.where(neighbors,a,0.).max(0)>threshold
    parts,n=label(binary_closing(strong,structure=np.ones(10)))
    ridges=[]
    used=np.zeros_like(strong)
    for j in range(1,n+1):
        ok=(parts==j)&strong
        if np.count_nonzero(ok)<8:continue
        ids=np.flatnonzero(ok)
        quality=float(v[ok].max()-threshold)
        if quality<1.:continue
        used|=ok
        anchors=[int(round(np.median(p[x])/25)*25) for x in np.array_split(ids,3)]
        ridges.append(dict(start=round(float(t[ids[0]]),2),stop=round(float(t[ids[-1]]),2),
            hz=anchors,excess=round(quality,1),slope=int(round(np.median(s[ok]))),
            simultaneous=round(float(np.sum(second&ok)*STEP),2)))
    total=float(used.sum()*STEP)
    parallel=float((used&second).sum()*STEP)
    weights=np.minimum(np.maximum(v-threshold,0),5)*used
    if weights.sum()<1.e-5:weights=np.ones_like(v)
    weights/=weights.sum()
    spread=float(np.sqrt(weights@(p-weights@p)**2))
    return stem,dict(duration=round(total,3),events=len(ridges),parallel=round(parallel,3),strength=round(float(np.max((v-threshold)*used)),2),
           rise=round(float(weights@(s>280)),3),flat=round(float(weights@(np.abs(s)<280)),3),center=round(float(weights@p)),
           spread=round(spread),threshold=round(float(threshold),2),ridges=ridges)
def main():
    check(FOCUS/'waveforms.sha256')
    files=paths('gibbon')
    with ThreadPoolExecutor(max_workers=3) as pool:data=dict(pool.map(measure,[p.stem for p in files]))
    path=FOCUS/'matched.json'
    save(path,data,True)
    freeze(FOCUS/'matched.sha256',[FOCUS/'waveforms.sha256',FOCUS/'contours.sha256',path,Path(__file__)])
    rows=jread(D/(T4['gibbon']+'.json'))
    for i in range(3):
        for p in dict.fromkeys(r['paths'][i] for r in rows):
            f=Path(p).stem
            print('ABC'[i],f[:7],{k:v for k,v in data[f].items() if k!='ridges'})
    for kind in ['queries','background']:
        chosen=[r['paths'][-1] for r in rows] if kind=='queries' else [r['paths'][-2] for r in rows if len(r['paths'])==5]
        v=[data[Path(f).stem] for f in chosen]
        print(kind,len(v),'any',sum(x['events']>0 for x in v),'quarter second',sum(x['duration']>.25 for x in v),
           'time quantiles',np.quantile([x['duration'] for x in v],[.05,.25,.5,.75,.95]).round(2))
if __name__=='__main__':main()

