"""Does derivative evidence from Perch transfer to another network on the waveform?"""
from catalog import *
from birdnet import cpu,session,predict
from scipy import signal
from scipy.ndimage import gaussian_filter
from metrics import boot_means,interval,csvout
from concurrent.futures import ThreadPoolExecutor
SR=48000
F=np.load(ROOT/'cache/attribute/freq.npy')
IN_BAND=(F>=180)&(F<=9500)
KEYS=['target','other','shift','level','matched']

def peaks(surface):
    # Fixed number of 40 ms × two-mel-channel cells across all conditions.
    k=int(np.ceil(.05*len(surface)*IN_BAND.sum()))
    a=np.where(IN_BAND,surface,-np.inf)
    ix=np.argpartition(a.ravel(),-k)[-k:]
    mask=np.zeros_like(surface,dtype=bool)
    mask.ravel()[ix]=True
    return mask
def shuffled(mask,energy,seed):
    # Each coarse band and level stratum keeps exactly its original number of deletions.
    rng=np.random.default_rng(seed)
    bands=np.broadcast_to(np.arange(len(F))//9,mask.shape)
    cuts=np.quantile(energy[:,IN_BAND],np.arange(.1,1,.1))
    group=11*bands+np.searchsorted(cuts,energy)
    out=np.zeros_like(mask)
    for g in np.unique(group[mask]):
        subset=(group==g)&IN_BAND
        out[subset]=rng.permutation(mask[subset])
    return out
def scoremaps(a,ids,ix,times):
    # No BirdNET values enter this calculation.
    z=a['mat'].astype('f')
    ex=a['exc'].astype('f')
    field=np.zeros((2,len(times),len(F)))
    rise=np.zeros(field.shape[1:])
    for w,start in enumerate(a['starts']):
        ind=np.floor((times-start)/.04).astype(int)
        ok=(ind>=0)&(ind<125)
        if not np.any(ok):continue
        source=ind[ok]
        x=ex[w,source]
        rise[ok]=np.maximum(rise[ok],x)
        for j,k in enumerate(ids):
            row=z[w,ix[k],source]
            value=row*(.20+np.minimum(3,x/.22)**1.75)
            field[j,ok]=np.maximum(field[j,ok],value)
    return field,rise
def signals(y,masks):
    f,t,z=signal.stft(y,SR,nperseg=2048,noverlap=1568)
    ii=np.minimum(74,(t/.04).astype(int))
    jj=np.searchsorted((F[:-1]+F[1:])*.5,f)
    def remove(mask):
        dense=mask[ii][:,jj].T
        soft=gaussian_filter(dense.astype('f'),(.95,.9))*(f[:,None]<10000)
        edited=z*(1.-.98*soft)
        return signal.istft(edited,SR,nperseg=2048,noverlap=1568)[1][:len(y)]
    waves=np.stack([remove(x) for x in [np.zeros_like(masks[0])]+masks])
    assert np.max(abs(waves[0]-y))<1.e-4
    delta=-10*np.log10((np.square(waves).sum(1)+1.e-9)/(np.square(waves[0]).sum()+1.e-9))
    return waves,delta
def prepare(r):
    f=stem(r)
    with np.load(ROOT/'cache/t3'/(f+'.npz')) as d:logits=d['l'].max(0)
    ids=np.where(BI>=0,logits[PI],-np.inf).argsort()[-2:][::-1]
    # If top-2 Perch species are absent from the original derivative cache, flag for separate extraction.
    with np.load(ROOT/'cache/attribute'/(f+'.npz')) as d:a={k:d[k] for k in d.files}
    ix={v:i for i,v in enumerate(a['ids'])}
    missing=set(PI[ids])-ix.keys()
    if missing:
        with np.load(ROOT/'cache/removal-extra'/(f+'.npz')) as d:
            assert np.array_equal(a['starts'],d['starts'])
            a['mat']=np.concatenate([a['mat'],d['mat']],axis=1)
            a['ids']=np.concatenate([a['ids'],d['ids']])
        ix={v:i for i,v in enumerate(a['ids'])}
    waves,meta=cpu(locate(r['paths'][0]),'main')
    with np.load(ROOT/'cache/bn_main'/(f+'.npz')) as d:b=d['l'].astype('f')
    answers=[]
    for j,k in enumerate(ids):
        wi=b[:,BI[k]].argmax()
        t0=max(0,meta['centers'][wi]-1.5)
        times=(t0+(np.arange(75)+.5)*.04)%meta['seconds']
        maps,exc=scoremaps(a,PI[ids],ix,times)
        target=peaks(maps[j])
        controls=[peaks(maps[1-j]),np.roll(target,37,axis=0),peaks(exc),shuffled(target,exc,2718+j)]
        assert all(x.sum()==target.sum() for x in controls)
        views,db=signals(waves[wi],[target]+controls)
        info=dict(audio=f,order=j+1,species=NAMES[k],perch=float(logits[PI[k]]),bird_ref=float(b[wi,BI[k]]))
        answers.append((BI[k],views,db,info))
    return answers

def samples():return rows(T3[0])[:200]
def gaps():
    items={}
    for r in samples():
        f=stem(r)
        with np.load(ROOT/'cache/t3'/(f+'.npz')) as d:logits=d['l'].max(0)
        top=PI[np.where(BI>=0,logits[PI],-np.inf).argsort()[-2:]]
        with np.load(ROOT/'cache/attribute'/(f+'.npz')) as d:missing=sorted(set(top)-set(d['ids']))
        if missing:items[f]=np.array(missing)
    return items
def run():
    rt=session()
    table=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for j,items in enumerate(pool.map(prepare,samples()),1):
            logits=predict(rt,np.concatenate([v[1] for v in items])).reshape(2,6,-1)
            for a,(k,_,db,info) in enumerate(items):
                score=logits[a,:,k]
                assert abs(float(score[0])-info['bird_ref'])<.15
                for m,key in enumerate(KEYS,1):
                    info[key]=float(score[0]-score[m])
                    info[key+'_db']=float(db[m])
                table.append(info)
            if j%50==0:print(j,flush=True)
    assert len(table)==400
    csvout(S/'removal.csv',table)
    stats={}
    for kind in ['all','confident']:
        part=table if kind=='all' else [r for r in table if r['perch']>=9 and r['bird_ref']>=-2]
        values=np.array([[r[m] for m in KEYS] for r in part])
        b=boot_means(values,[r['audio'] for r in part])
        records={}
        for j,key in enumerate(KEYS):
            delta=values[:,0]-values[:,j]
            records[key]=dict(n=len(part),mean_drop=float(values[:,j].mean()),diff=float(delta.mean()),
                paired_ci=interval(b[:,0]-b[:,j]),removed_dB=float(np.mean([r[key+'_db'] for r in part])))
            print(kind,len(part),key,round(records[key]['mean_drop'],3),np.round(records[key]['paired_ci'],3))
        stats[kind]=records
    save(S/'removal.json',stats)
if __name__=='__main__':
    if 'gaps' in sys.argv:print('extra maps needed',len(gaps()))
    else:run()
