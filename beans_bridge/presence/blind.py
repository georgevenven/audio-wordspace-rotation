from common import *
from choices import task,freeze_jobs
from scipy.special import softmax,logsumexp
import numpy as np,csv,sys,time
from concurrent.futures import ThreadPoolExecutor
ASSETS=BASE/'beans_gap/perch'
MAPPING=ASSETS/'groups.csv'
assert hashfile(MAPPING)=='f7e5909095c338a4975457f2052bd7080328d7ee379aeedbf328059a4c6bf6ea'
with MAPPING.open() as f:TABLE=list(csv.DictReader(f))
NAMES=[x['name'] for x in TABLE]
MAP=dict(zip(LABELS,['Aves','Amphibia','Mammalia','Insecta']))
PRIOR=np.array([1367553,55051,15389,63366])/1542778
MASK=np.array([[x['group']==m for m in MAP.values()] for x in TABLE],float)
TAGS=['t2','t2down','t2up']
SYS="""You are a field bioacoustician. You will see the most strongly activated scientific names from a frozen sound recognizer for successive short intervals of one recording. Scores are logits, larger means more evidence, and the intervals can overlap. Use your knowledge of which animals these names denote. A recognizer can hallucinate plausible relatives and is biased toward birds. Favor convincing or sustained matches and avoid interpreting every low-ranking species as present. The question is about audible vocalizations in the recording. Reply only Yes or No."""
def qinput(q,d):
    title=q.replace('<Audio><AudioHere></Audio>','').strip()
    return task(d['evidence']+'\n\n'+title,['Yes','No'],system=SYS)
def describe(l):
    rows=[]
    for k,s in enumerate(l):
        ix=np.argsort(s)[-1:-7:-1]
        rows.append('Interval '+str(k+1)+' | '+', '.join(f'{NAMES[i]} {s[i]:.1f}' for i in ix))
    return '\n'.join(rows)
def odds(m):
    m=np.clip(m,1e-10,1-1e-10)
    return np.log(m/(1-m))
def audio(path):
    stem=Path(path).stem
    results=[];alll=[];s={}
    for i,k in enumerate(TAGS):
        with np.load(ROOT/'cache'/k/(stem+'.npz')) as data:
            l=data['l'].astype(float);peak=data['peak']
            m=softmax(l,axis=1)@MASK
            if i==0:
                text=describe(l) if np.any(peak>1e-9) else 'Digital silence.'
                s['raw_pool']=softmax(l.mean(0))@MASK
                s['peak_weight']=np.average(m,axis=0,weights=peak**.5+1.e-7)
                s['highest']=MASK[np.argmax(l.max(axis=0))]
            mean=m.mean(0)
            s[['native','slower','faster'][i]]=mean
            results.append(mean);alll.append(l.mean(0))
    s['tta']=np.average(results,axis=0,weights=[2,1,1])
    s['median']=np.median(np.stack(results),axis=0)
    s['geo']=softmax(np.average(alll,axis=0,weights=[2,1,1]))@MASK
    if text=='Digital silence.':s={k:np.zeros(4) for k in s}
    return stem,dict(evidence=text,mass={k:v.tolist() for k,v in s.items()})
def main():
    rows=[x for t in LABELS for x in jread(D/(t+'.json'))];assert len(rows)==4940
    paths=sorted({x['paths'][0] for x in rows})
    dest=P/'acoustics.json'
    if dest.exists():lookup=jread(dest)
    else:
        with ThreadPoolExecutor(max_workers=3) as pool:
            lookup=dict(pool.map(audio,paths))
        save(dest,lookup,True)
    jobs={};pred={}
    for i,r in enumerate(rows):
        key=r['id'];j=LABELS.index(r['task']);f=lookup[Path(r['paths'][0]).stem]
        jobs[key]=qinput(r['question'],f)
        pred[key]={k:float(odds(v[j])-odds(PRIOR[j])) for k,v in f['mass'].items()}
    assert len(jobs)==4940
    store=P/'odds.json'
    if store.exists():assert jread(store)==pred
    else:save(store,pred,True)
    freeze_jobs(P/'runs/names',jobs,['docs/presence.md','presence/blind.py','bridge/perch.py','presence/acoustics.json','presence/odds.json',*['data/'+t+'.json' for t in LABELS]])
    for t in LABELS:
        side=[r['id'] for r in rows if r['task']==t]
        print(t,len(side),{k:sum(pred[r][k]>0 for r in side) for k in pred[side[0]]},'uncertain',sum(abs(pred[r]['tta'])<=np.log(3) for r in side))
if __name__=='__main__':main()
