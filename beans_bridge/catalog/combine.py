"""Push the species distribution through Glimmer's categorical dictionary with no fitting."""
from prepare import *
from choices import answers
from scipy.special import softmax
import numpy as np,time
from concurrent.futures import ThreadPoolExecutor

PRIOR=np.array([1367553,55051,15389,63366])/1542778
TAGS=('t2','t2down','t2up')
VIEW=('native','slower','faster')
def ratios(x):
    return (np.asarray(x,dtype=float)/PRIOR)
def logodds(x):
    t=np.clip(x,1.e-10,1-1.e-10)
    return np.log(t/(1-t))
def matrix():
    rec=answers(CAT/'dictionary')
    assert set(rec)=={str(i) for i in range(14795)}
    assert all(v['symbols']==list('ABCDE') for v in rec.values())
    a=np.array([rec[str(i)]['logits'] for i in range(len(rec))])
    soft=softmax(a,axis=1)
    hard=np.eye(5)[np.argmax(a,axis=1)]
    shuf=soft[np.random.default_rng(7349).permutation(len(rec))]
    return np.ascontiguousarray(np.column_stack([m[:,:4] for m in [soft,hard,shuf]]))
def paths():
    rows=[r for t in LABELS for r in jread(D/(t+'.json'))]
    assert len(rows)==4940
    clips=sorted({Path(r['paths'][0]).stem for r in rows})
    assert len(clips)==3733
    return clips
def reduce_clip(stem,table):
    v={}
    means=[]
    for i,name in enumerate(TAGS):
        with np.load(ROOT/'cache'/name/(stem+'.npz')) as data:
            raw=data['l'].astype(float);peak=data['peak']
        assert raw.ndim==2 and raw.shape[1]==len(table)
        window=softmax(raw,axis=1)@table
        if i==0:
            v['top']=table[np.argmax(raw.max(0)),:4]
            v['raw_pool']=softmax(raw.mean(0))@table[:,:4]
            v['peak_weight']=np.average(window[:,:4],axis=0,weights=peak**.5+1.e-7)
            silent=not np.any(peak>1e-9)
        m=window.mean(0)
        v[VIEW[i]]=m[:4]
        means.append(m)
    y=np.average(means,axis=0,weights=[2,1,1]).reshape(3,4)
    v.update(soft=y[0],hard=y[1],shuffled=y[2])
    if silent:v={k:np.zeros(4) for k in v}
    assert all(np.isfinite(a).all() and np.all(a>=0) and a.sum()<1.000001 for a in v.values())
    return stem,{k:a.tolist() for k,a in v.items()}
def dominant(z):
    m=np.array([z[k] for k in ('native','native','slower','faster','raw_pool','peak_weight')])
    a=ratios(m)
    return np.divide(a,a.sum(1,keepdims=True),out=np.full_like(a,.25),where=a.sum(1,keepdims=True)>0)
def main():
    mat=matrix();start=time.time();clips=paths()
    with ThreadPoolExecutor(max_workers=3) as pool:
        v=dict(pool.map(lambda s:reduce_clip(s,mat),clips))
    print(len(v),'clips',round(time.time()-start,2),'seconds')
    dest=CAT/'probabilities.json'
    if dest.exists():assert jread(dest)==v
    else:save(dest,v,True)
    freeze(CAT/'blind.sha256',[dest,CAT/'dictionary/answers.sha256',ROOT/'bridge/perch.py',Path(__file__)])
if __name__=='__main__':main()

