"""Paired estimates from the frozen decision table. Needs only NumPy and the local tables."""
from pathlib import Path
from collections import Counter,defaultdict
import csv
import sys
import json
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from predict import read

TASKS=['bird-presence','amphibian-presence','insect-presence','mammal-presence']
METHODS=['perch_f','perch_t','perch_ft','perch_all','song_f','song_t','song_ft','song_all','mel_f','mel_t','direct']
PRIMARY=[('perch_f','perch_t'),('perch_ft','perch_f'),('song_f','song_t'),('song_ft','song_f')]
SECONDARY=[('mel_f','mel_t')]
for e in ('perch','song'):
    SECONDARY += [(e+'_ft',e+'_t'),(e+'_all',e+'_ft'),(e+'_all',e+'_f')]
    SECONDARY += [(e+'_'+m,'mel_'+m) for m in ('f','t')]
    SECONDARY += [(e+'_'+m,'direct') for m in ('f','t','ft','all')]
SECONDARY += [('perch_'+m,'song_'+m) for m in ('f','t','ft','all')]

def interval(x,alpha=.05):
    return np.nanquantile(x,[alpha/2,1.-alpha/2]).tolist()

def rate(pos,neg):
    d=pos[:,None]-neg[None,:]
    return float(np.mean(np.sign(d)*.5+.5))

def timing_rules(table,target,ratings):
    # Use the sign specified before any calls. Ties receive half rank credit.
    rules={}
    for enc in ['perch','song','mel']:
        raw=np.array([[int(c) for c in r[enc][-4:]] for r in table])
        contrast=raw[:,2:].sum(1)-raw[:,:2].sum(1)
        rules[enc+'_simple']=contrast*np.repeat([1,-1,0,0],120)
        rules[enc+'_astra']=ratings[:,METHODS.index(enc+'_f')]
    rules['direct_astra']=ratings[:,METHODS.index('direct')]
    rules['dominant_frequency']=np.array([r['dominant_hz'] for r in table])*np.repeat([1,-1,0,0],120)
    out={}
    for m,s in rules.items():
        vals=[]
        for i in (0,1):
            use=np.arange(480)//120==i
            vals.append(rate(s[use & (target==1)],s[use & (target==0)]))
        out[m]=dict(bird=vals[0],amphibian=vals[1],mean=float(np.mean(vals)))
    return out

def consistency(table,ratings):
    letters='BJEPLMNX'
    result={}
    for i,m in enumerate(METHODS):
        group=defaultdict(list)
        if m!='direct':
            enc,part=m.split('_')
            idx=[letters.index(v) for v in dict(f='LMNX',t='BJE',ft='BJELMNX',all=letters)[part]]
        for v,a in zip(table,ratings[:,i]):
            key=tuple(v['direct']) if m=='direct' else tuple(v[enc][j] for j in idx)
            group[v['task'],key].append(int(a))
        repeat=[x for x in group.values() if len(x)>1]
        conflict=[x for x in repeat if min(x)<5<=max(x)]
        result[m]=dict(distinct=len(group),repeat_groups=len(repeat),repeat_rows=sum(map(len,repeat)),
                       conflicting_groups=len(conflict),conflicting_rows=sum(map(len,conflict)))
    return result

def prep(y,scores,hz):
    # One membership column per rating, target and condition for weighted AUROC.
    idx=y[:,None]*10+scores
    hist=(idx[:,:,None]==np.arange(20)).reshape(len(y),-1).astype(float)
    pos,neg=np.nonzero((y[:,None]>y[None,:]) & (np.abs(np.log2(hz[:,None]/hz[None,:]))<=1/12))
    rank=.5+.5*np.sign(scores[pos]-scores[neg])
    return hist,pos,neg,rank

def weighted(weights,hits,design):
    hist,i,j,rank=design
    correct=weights@hits/weights.sum(1,keepdims=True)
    counts=(weights@hist).reshape(len(weights),len(METHODS),2,10)
    neg=counts[:,:,0,:]
    pos=counts[:,:,1,:]
    auc=((neg.cumsum(2)-.5*neg)*pos).sum(2)/(neg.sum(2)*pos.sum(2))
    wp=weights[:,i]*weights[:,j]
    matched=(wp@rank)/wp.sum(1,keepdims=True)
    return np.stack([correct,auc,matched],axis=-1)

def analyze(rows,table,draws=20000):
    assert len(rows)==len(table)==480
    assert all(all(r[k]==v[k] for k in ('path','id','task')) for r,v in zip(rows,table))
    species,sp=np.unique([r['species'] for r in rows],return_inverse=True)
    assert len(species)==270
    y=np.array([int(r['gold']) for r in rows])
    s=np.array([[int(r[k+'_rating']) for k in METHODS] for r in rows])
    hz=np.array([v['dominant_hz'] for v in table])
    votes=(s>=5).astype(int)
    assert np.array_equal(votes,[[int(r[k]) for k in METHODS] for r in rows])
    assert 0<=s.min() and s.max()<=9
    hit=(votes==y[:,None]).astype(float)
    tasks=[np.arange(i*120,i*120+120) for i in range(4)]
    assert all(sum(y[g])==60 and all(rows[idx]['task']==TASKS[i] for idx in g) for i,g in enumerate(tasks))
    designs=[prep(y[g],s[g],hz[g]) for g in tasks]
    point=np.stack([weighted(np.ones((1,len(g))),hit[g],d)[0] for g,d in zip(tasks,designs)])
    rng=np.random.default_rng(776411)
    assert draws%250==0
    boot=[]
    for _ in range(draws//250):
        cluster=rng.multinomial(len(species),[1/len(species)]*len(species),size=250).astype(float)
        w=cluster[:,sp]
        boot.append(np.stack([weighted(w[:,g],hit[g],d) for g,d in zip(tasks,designs)],axis=1))
    boot=np.concatenate(boot)
    assert np.isfinite(boot).all()
    mean=point.mean(0)
    avg=boot.mean(1)
    results={'n':len(rows),'species':len(species),'tasks':TASKS,'draws':draws,'methods':{},'contrasts':{},
             'pair_counts':{},'negative_taxa':{},'consistency':consistency(table,s),
             'band_baselines':timing_rules(table,y,s)}
    metrics=['accuracy','auc','matched_auc']
    for name,g,d in zip(TASKS,tasks,designs):
        _,p,n,_=d
        assert np.all(sp[g[p]]!=sp[g[n]])
        results['pair_counts'][name]=dict(pairs=len(p),files=len(np.unique(np.r_[p,n])))
        results['negative_taxa'][name]=dict(Counter(rows[j]['taxon'] for j in g if y[j]==0))
    for i,m in enumerate(METHODS):
        summary={k:float(mean[i,j]) for j,k in enumerate(metrics)}
        summary['ci95']={k:interval(avg[:,i,j]) for j,k in enumerate(metrics)}
        summary.update(n=480,hits=int(hit[:,i].sum()),tp=int((votes[:,i]*y).sum()),tn=int(((1-votes[:,i])*(1-y)).sum()),
                       sensitivity=float(votes[y==1,i].mean()),specificity=float(1-votes[y==0,i].mean()),by_task={})
        for t,(name,g) in enumerate(zip(TASKS,tasks)):
            a={k:float(point[t,i,j]) for j,k in enumerate(metrics)}
            false=y[g]==0
            tp=int(votes[g[~false],i].sum())
            tn=int(60-votes[g[false],i].sum())
            a.update(n=120,hits=tp+tn,tp=tp,tn=tn,sensitivity=tp/60,specificity=tn/60)
            assert np.isclose(a['auc'],rate(s[g[~false],i],s[g[false],i]))
            summary['by_task'][name]=a
        results['methods'][m]=summary
        print(f"{m:12} {summary['hits']:3d} {mean[i,0]*100:5.1f}",' '.join(f'{x*100:5.1f}' for x in point[:,i,0]),'AUROC',round(float(mean[i,1]),3),'matched',round(float(mean[i,2]),3))
    for a,b in PRIMARY+SECONDARY:
        i,j=METHODS.index(a),METHODS.index(b)
        primary=(a,b) in PRIMARY
        d=hit[:,i]-hit[:,j]
        rec=dict(primary=primary,gain=int((d>0).sum()),loss=int((d<0).sum()))
        for c,k in enumerate(metrics):
            delta=avg[:,i,c]-avg[:,j,c]
            item=dict(change=float(mean[i,c]-mean[j,c]),ci95=interval(delta))
            if primary and c==0:
                item['ci9875']=interval(delta,.05/len(PRIMARY))
            item['by_task']={n:dict(change=float(point[t,i,c]-point[t,j,c]),
                                      ci95=interval(boot[:,t,i,c]-boot[:,t,j,c])) for t,n in enumerate(TASKS)}
            rec[k]=item
        results['contrasts'][a+'-vs-'+b]=rec
        if primary or b.startswith('mel') or a.endswith('all') and b.endswith('ft'):
            z=rec['accuracy']
            print(a,'minus',b,'gain/loss',rec['gain'],rec['loss'],'delta,CI95,adj',np.round(100*np.array([z['change'],*z['ci95'],*z.get('ci9875',[])]),2))
    return results

if __name__=='__main__':
    with (ROOT/'scored.csv').open() as f:
        results=analyze(list(csv.DictReader(f)),read('evidence.json'))
    (ROOT/'summary.json').write_text(json.dumps(results,indent=1,allow_nan=False)+'\n')
