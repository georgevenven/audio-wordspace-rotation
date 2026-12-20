"""Compare physics on the exact same grid. No natural-language reference answers are read."""
from physical import *
import sys
from scipy.stats import spearmanr
TASKS=['crow-description','t1-description-mcq','zebra-description','t1-caption','t1-snr-regression']
def pooled(m,n):
    if m.shape[1]==n:return m.T
    assert (m.shape[1]+4)//5==n
    y=m.T;ix=np.arange(0,len(y),5)
    return 10*np.log10(np.maximum(np.add.reduceat(10**(np.clip(y,-140,40)/10),ix,axis=0)/np.diff(np.r_[ix,len(y)])[:,None],1.e-14))
def actual(f,h):
    p=ROOT/'cache/crow-description'/(f+'.npz')
    if not p.exists():p=ROOT/'cache/general'/(f+'.npz')
    with np.load(p) as d:
        fields={'mel':d['mel'].astype('f'),'decoder':d['decoder'].astype('f')}
    fields['aligned']=np.load(ROOT/'cache/offsets'/(f+'.npy')).astype('f')
    return {k:pooled(v,len(h))[:,BINS] for k,v in fields.items()}
def read(f):
    h=read_state(f)
    fields={k:v[:,BINS] for k,v in projections(h).items()}
    fields['blend']=primary(h)
    fields.update(actual(f,h))
    m=fields.pop('mel')
    freq=frequency()
    truth=m.argmax(1);level=m.max(1);active=level>level.max()-13
    assert active.any()
    result={}
    for k,p in fields.items():
        est=p.argmax(1)
        d=np.abs(truth[active]-est[active])
        db=p.max(1)
        e=spearmanr(level,db).statistic if min(np.ptp(level),np.ptp(db))>0 else 0.
        result[k]=[int((d<=2).sum()),int(len(d)),float((d<=2).mean()),float(e),
            np.abs(freq[truth[active]]-freq[est[active]]).tolist()]
    return result
def evaluate(t,limit=None):
    files=list(dict.fromkeys(stem(r) for r in jread(D/(t+'.json'))))[:limit]
    items=[read(f) for f in files]
    report={}
    for k in items[0]:
        vals=[v[k] for v in items]
        n=sum(a[1] for a in vals)
        errors=np.concatenate([a[-1] for a in vals])
        assert n==len(errors)
        report[k]=dict(files=len(items),frames=n,within_two=sum(a[0] for a in vals)/n,
                       mean_clip=float(np.mean([a[2] for a in vals])),envelope_rho=float(np.mean([a[3] for a in vals])),
                       median_hz=float(np.median(errors)),mean_hz=float(errors.mean()))
    print(t,len(items),{k:[round(v[j],3) for j in ['within_two','envelope_rho']] for k,v in report.items()},flush=True)
    return report
if __name__=='__main__':
    if len(sys.argv)>1:
        for t in TASKS[:2]:evaluate(t,int(sys.argv[1]))
    else:save(A/'physics.json',{t:evaluate(t) for t in TASKS})

