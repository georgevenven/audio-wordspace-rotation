"""Score the frozen two-recording assignment and text-only check without running models."""
import csv,json,re,sys
from pathlib import Path
from collections import Counter
from math import comb
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from score import parse_options,verify
from sample import rows
CODES={'neural':'p21','reversed':'v81','mel':'h34','direct':'k75','combined':'w16'}

def parse(filename):
    original=(ROOT/'responses'/f'{filename}.txt').read_text()
    clean=original.translate(str.maketrans({'\u200b':None,'С':'C','В':'B','А':'A'}))
    lines=clean.splitlines()
    is_text=filename=='e02'
    assert len(lines)==(16 if is_text else 8)
    values=[]
    for i,line in enumerate(lines):
        index,text=line.split(None,1)
        assert index==f'{i+1:02d}'
        letters=''.join(text.split())
        assert len(letters)==12 and set(letters)<=set('ABCD' if is_text else 'AB')
        values+=list(letters)
    return values

def exact_null(direction,sources):
    # Offset in total number correct across both presentations relative to n.
    dist=Counter({0:1})
    for src in sorted(set(sources)):
        group=direction[sources==src]
        plus,minus,zero=[int((group==s).sum()) for s in [1,-1,0]]
        assert len(group)==48 and plus+minus+zero==48
        law=Counter()
        for a in range(plus+1):
            for b in range(minus+1):
                c=24-a-b
                if 0<=c<=zero:
                    diff=2*(a-b)-(plus-minus)
                    law[diff]+=comb(plus,a)*comb(minus,b)*comb(zero,c)
        assert sum(law.values())==comb(48,24)
        new=Counter()
        for i,ni in law.items():
            for j,nj in dist.items():new[i+j]+=ni*nj
        dist=new
    assert all(dist[x]==dist[-x] for x in list(dist))
    return dist

def writecsv(name,items):
    with (ROOT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)

def matches(meta):
    pairs=json.loads((ROOT/'pairs.json').read_text())
    tags=json.loads((ROOT/'evidence.json').read_text())
    pred={k:np.array(parse(code)) for k,code in CODES.items()}
    truth=np.array([p['gold'] for p in pairs])
    src=np.array([p['source'] for p in pairs])
    assert Counter(zip(src,truth))=={(s,k):24 for s in ('xeno-canto','inaturalist') for k in 'AB'}
    hit={k:(v==truth).astype(int) for k,v in pred.items()}
    hit['reversed']=1-hit['reversed']
    joint=hit['neural']+hit['reversed']
    hit['averaged']=joint/2
    vote=(pred['neural']=='A').astype(int)-(pred['reversed']=='A').astype(int)
    assert np.array_equal(1+np.where(truth=='A',vote,-vote),joint)
    null=exact_null(vote,src)
    obs=int(joint.sum()-len(pairs))
    p=sum(v for d,v in null.items() if abs(d)>=abs(obs))/sum(null.values())
    rng=np.random.default_rng(740126)
    draws=np.hstack([rng.choice(np.where(src==s)[0],size=(40000,48),replace=True) for s in sorted(set(src))])
    def stats(v):
        lo,hi=np.quantile(v[draws].mean(1),[.025,.975])
        return {'avg':float(v.mean()),'total':float(v.sum()),'ci95':[float(lo),float(hi)],
                'by_source':{s:float(v[src==s].sum()) for s in sorted(set(src.tolist()))}}
    report={'n':len(pairs),'by_mode':{k:stats(v) for k,v in hit.items()},'two_sided_p':p,
            'both_right':int(sum(joint==2)),'both_wrong':int(sum(joint==0)),'unchanged_letter':int(sum(joint==1)),
            'comparisons':{}}
    for a,b in [('neural','mel'),('combined','direct'),('direct','neural')]:
        delta=hit[a]-hit[b]
        report['comparisons'][a+' vs '+b]=dict(gains=int(sum(delta==1)),losses=int(sum(delta==-1)),**stats(delta))
    records=[]
    def caption(key):
        row=meta[key]
        return parse_options(row['messages'][0]['content'])['abcd'.index(row['messages'][1]['content'].lower().strip())]
    for i,r in enumerate(pairs):
        assert caption(r['one'])==r[r['gold']] and caption(r['two'])==r['B' if r['gold']=='A' else 'A']
        assert all(meta[r[k]]['source_datasets']==[r['source']] for k in ('one','two'))
        records.append(dict(group=i//12+1,row=i%12+1,**r,**{k:v[i] for k,v in pred.items()},
                    reverse_gold='B' if truth[i]=='A' else 'A',both_hits=int(joint[i]),
                    first=tags['combined'][r['one']],second=tags['combined'][r['two']]))
    writecsv('assignments.csv',records)
    return report

def text_controls(meta):
    initial=list(csv.DictReader((ROOT.parent/'predictions.csv').open()))[:96]
    held=json.loads((ROOT/'options.json').read_text())
    ids=[r['id'] for r in initial+held]
    answers=[r['text'] for r in initial]+['ABCD'[r['order']['ABCD'.index(v)]] for r,v in zip(held,parse('e02'),strict=True)]
    assert len(ids)==len(set(ids))==len({meta[k]['audio_paths'][0] for k in ids})==288
    choices=[parse_options(meta[k]['messages'][0]['content']) for k in ids]
    # Exploratory text-only rarity rule. No gold labels involved in prediction.
    def words(s):return re.findall('[a-z]+',s.lower())
    freq=Counter(w for question in choices for opt in question for w in set(words(opt)))
    def rarity(s):return np.mean([np.log(4*len(ids)/freq[w]) for w in words(s)])
    data=[]
    nrare=[0,0]
    for i,(key,group,answer) in enumerate(zip(ids,choices,answers,strict=True)):
        gold=meta[key]['messages'][1]['content'].strip().upper()
        for letter,s in zip('ABCD',group):
            nrare[int(letter==gold)]+=int(any(freq[w]==1 for w in words(s)))
        pred='ABCD'[np.argmax([rarity(a) for a in group])]
        data.append(dict(id=key,source=meta[key]['source_datasets'][0],split='initial' if i<96 else 'permuted',
                         gold=gold,text=answer,rarity=pred,longest='ABCD'[np.argmax([len(a) for a in group])]))
    writecsv('text_predictions.csv',data)
    result={}
    for k,subset in [('initial',data[:96]),('permuted',data[96:]),('all',data)]:
        result[k]=dict(n=len(subset),**{m:sum(r[m]==r['gold'] for r in subset) for m in ('text','rarity','longest')})
    result['singleton_word_counts']={'correct':nrare[1],'distractors':nrare[0]}
    return result

if __name__=='__main__':
    for d in [ROOT,ROOT.parent]:
        for name in ['inputs.sha256','responses.sha256']:verify(d,name)
    verify(ROOT,'options.sha256')
    meta={r['id']:r for r in rows()}
    report={'paired':matches(meta),'text':text_controls(meta)}
    (ROOT/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=1))
