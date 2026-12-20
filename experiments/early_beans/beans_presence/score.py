"""Score every prediction on the official binary questions and run paired controls."""
import csv,json,sys,re
from collections import Counter
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from math import comb
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT.parent/'beans_tier4/official')]
from batches import CODES,TASKS,payloads,Q
from select_clips import release,choose
from beans_next.metrics import score_sample
NBOOT=30000

def load(file):return json.loads((ROOT/file).read_text())
def check_hashes(filename):
    for line in (ROOT/filename).read_text().splitlines():
        digest,path=line.split('  ',1)
        assert sha256((ROOT/path).read_bytes()).hexdigest()==digest,path

def responses(code):
    lines=(ROOT/'responses'/f'{code}.txt').read_text().replace('\u200b','').splitlines()
    pred={}
    for line in lines:
        num,rest=line.split(None,1)
        i=int(num)
        assert i not in pred and 1<=i<=40
        digits=''.join(rest.split())
        if re.fullmatch(r'[01]{10}',digits):
            pred[i]=list(map(int,digits))
    return np.array([value for i in range(1,41) for value in pred.get(i,[-1]*10)])

def score_binary(y,a):
    tp=int(np.sum((a==1)&(y==1)))
    tn=int(np.sum((a==0)&(y==0)))
    npos=int((y==1).sum());nneg=len(y)-npos
    return dict(n=len(y),hits=tp+tn,accuracy=(tp+tn)/len(y),positive=npos,negative=nneg,
                TP=tp,TN=tn,FN=npos-tp,FP=nneg-tn,sensitivity=tp/npos if npos else None,
                specificity=tn/nneg if nneg else None,valid=int(sum(a>=0)))

def chance_test(y,p,source):
    # Exact null under all within-source balanced label reallocations, conditional on the predictions.
    law=Counter({0:1})
    for s in sorted(set(source)):
        mask=source==s
        n=int(mask.sum());m=int(p[mask].sum())
        assert y[mask].sum()==n//2
        nxt=Counter()
        for hits in range(max(0,m-n//2),min(m,n//2)+1):
            count=comb(m,hits)*comb(n-m,n//2-hits)
            for a,w in law.items():nxt[a+n//2-m+2*hits]+=w*count
        law=nxt
    obs=int(np.sum(p==y))
    return sum(w for z,w in law.items() if abs(z-100)>=abs(obs-100))/sum(law.values())

def boot_columns(ids,values,strata=None):
    # Draw entire clusters with replacement, keeping every method paired.
    rng=np.random.default_rng(183007)
    if strata is None:strata=np.zeros(len(ids))
    intervals=np.zeros((NBOOT,values.shape[1]))
    count=np.zeros(NBOOT)
    for level in np.unique(strata):
        mask=strata==level
        labs,idx=np.unique(ids[mask],return_inverse=True)
        counts=np.bincount(idx)
        sums=np.zeros((len(labs),values.shape[1]))
        np.add.at(sums,idx,values[mask])
        draws=rng.multinomial(len(labs),np.ones(len(labs))/len(labs),size=NBOOT)
        count+=draws@counts
        intervals+=draws@sums
    return intervals/count[:,None]

def ci(samples):return np.quantile(samples,[.025,.975]).tolist()

def evaluate_task(records):
    y=np.array([r['gold'] for r in records])
    src=np.array([r['source'] for r in records])
    species=np.array([r['species'] for r in records])
    taxon=np.array([r['taxon'] for r in records])
    muted=np.array([r['silent'] for r in records])
    group=np.array([min(r['id'],r['donor']) for r in records])
    preds={k:np.array([r[k] for r in records]) for k in (*CODES,'hz_rule','donor_aligned')}
    assert all(v>=0 for p in preds.values() for v in p)
    assert np.array_equal(np.unique(group,return_counts=True)[1],np.full(100,2))
    assert len(y)==200 and sum(y)==100
    correct={k:(v==y).astype(int) for k,v in preds.items()}
    keys=list(preds)
    raw=np.column_stack([correct[k] for k in keys])
    draws=boot_columns(species,raw)
    bs={k:draws[:,i] for i,k in enumerate(keys)}
    hit={}
    for name,p in preds.items():
        by_src={str(s):score_binary(y[src==s],p[src==s]) for s in sorted(set(src))}
        by_taxon={str(t):score_binary(y[taxon==t],p[taxon==t]) for t in sorted(set(taxon))}
        avg_species={i:np.mean([np.mean(correct[name][species==s]) for s in sorted(set(species[y==i]))]) for i in [0,1]}
        hit[name]=dict(**score_binary(y,p),ci_species=ci(bs[name]),by_source=by_src,by_taxon=by_taxon,
               class_balanced_equal_species=float(np.mean(list(avg_species.values()))),
               excluding_silence=score_binary(y[~muted],p[~muted]),
               p_conditional=chance_test(y,p,src))
    contrasts={}
    for first,second in [('neural','swapped'),('neural','mel'),('combined','direct'),('neural','direct'),
                         ('neural','hz_rule'),('combined','neural'),('combined','hz_rule')]:
        diff=correct[first]-correct[second]
        swapped=second=='swapped'
        distribution=boot_columns(group,diff[:,None],src)[:,0] if swapped else bs[first]-bs[second]
        contrasts[first+'-'+second]=dict(delta=float(diff.mean()),gains=int(sum(diff>0)),losses=int(sum(diff<0)),
              ci95=ci(distribution),cluster='swap pair within source' if swapped else 'species')
    return dict(n_species=len(set(species)),scores=hit,contrasts=contrasts,
            donor_agreement=int(sum(preds['neural']==preds['donor_aligned'])),
            same_row_agreement=int(sum(preds['neural']==preds['swapped'])),
            same_gold_as_donor=sum(r['gold']==r['donor_gold'] for r in records))

def collect():
    check_hashes('inputs.sha256');check_hashes('responses.sha256')
    data=load('manifest.json')
    assert data==choose()
    meta={r['id']:r for r in release()}
    cards=load('cards.json')
    prompts,order=payloads(data,cards)
    assert order==load('donors.json')
    models={k:responses(v) for k,v in CODES.items()}
    audit=load('audit.json')
    for k,code in CODES.items():
        assert prompts[k]==(ROOT/'inputs'/f'{code}.txt').read_text()
        act=audit[code]
        assert (act['model'],act['reasoningEffort'],act['runCount'],act['entire_prompt_verified'],act['status'])==('gpt-6.3-astra','low',1,True,'completed')
    models['donor_aligned']=models['swapped'][order]
    z=np.load(ROOT/'vectors.npz')
    assert list(z['ids'])==[r['id'] for r in data] and len(set(z['audio_sha256']))==400
    results=[]
    for i,r in enumerate(data):
        key=r['id'];m=meta[key]
        j=order[i]
        assert r['source']==data[j]['source'] and r['task']==data[j]['task'] and i!=j and order[j]==i
        assert m['messages'][0]['content']=='<Audio><AudioHere></Audio> '+Q[i//200]+' Answer Yes or No.'
        actual=m['messages'][1]['content'];gold=int(actual=='Yes')
        assert actual in ('Yes','No')
        rec=json.loads(m['metadata'])
        pred={k:int(v[i]) for k,v in models.items()}
        silent=bool(z['silent'][i])
        f=int(z['direct'][i,1])
        pred['hz_rule']=int(not silent and (f>=2000 if i<200 else f<2000))
        for key2,answer in pred.items():
            text={0:'No',1:'Yes',-1:''}[answer]
            scored=score_sample(SimpleNamespace(labels=actual,metadata={}),post=SimpleNamespace(text=text),
                                raw_predictions=[text],task_type='presence_binary')
            assert scored['top1_accuracy']==int(gold==answer)
        results.append(dict(**r,group=i//10+1,position=i%10+1,taxon=rec['class'],species=rec['species'],
          gold=gold,**pred,donor=data[j]['id'],donor_gold=int(meta[data[j]['id']]['messages'][1]['content']=='Yes'),
          silent=silent,median_hz=f if not silent else '',neural_input=cards[i]['neural'],direct_input=cards[i]['direct']))
    return results

if __name__=='__main__':
    rows=collect()
    with (ROOT/'predictions.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    full={}
    for t in TASKS:
        a=evaluate_task([r for r in rows if r['task']==t])
        full[t]=a
        print(t,'distinct species',a['n_species'],'same gold as donor',a['same_gold_as_donor'],'agreement after undoing swap',a['donor_agreement'])
        for k,s in a['scores'].items():
            print(k,s['hits'],s['TP'],s['TN'],'CI',np.round(100*np.array(s['ci_species']),1),'equal-species',round(s['class_balanced_equal_species'],3),'conditional p',round(s['p_conditional'],6),
                 'by taxon',[(c,v['hits'],v['n']) for c,v in s['by_taxon'].items()])
        for k,d in a['contrasts'].items():print(k,d['gains'],d['losses'],np.round(100*np.array([d['delta'],*d['ci95']]),1))
    (ROOT/'summary.json').write_text(json.dumps(full,indent=2)+'\n')
