"""Recompute the label join, direct scores, exact test and fair text baselines offline."""
from collections import Counter,defaultdict
from fractions import Fraction
from itertools import combinations,product
from pathlib import Path
from math import prod
import csv
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from common import ARMS,TAGS,KEYS,ROOT,answers,canon,check,csvout,read,save
from prompts import shuffle


def scores(transcript,reply,r):
    bits=[float(x==y) for x,y in zip(reply,r['gold'],strict=True)]
    hits=[float(x==y) for x,y in zip(transcript,r['transcript'],strict=True)]
    info=dict(zip(KEYS,bits))
    info.update(all=float(all(bits)),events=sum(hits)/4,complete=float(all(hits)),after=sum(hits[2:])/2)
    for j,v in enumerate(hits):
        info['event'+str(j+1)]=v
    derived=answers(transcript,r['stretch'])
    info['consistent']=float(derived==reply)
    for k,x,y in zip(KEYS,reply,derived,strict=True):
        info['follow_'+k]=float(x==y)
    info['legal_first_pair']=float(transcript[:2] in ('DM','MD'))
    info['predicted_unknown']=float(reply[3]=='Y')
    info['predicted_both']=float(reply[1]=='B')
    return info


def normalized(a,b,mode):
    if mode=='bag':
        overlap=(Counter(a)&Counter(b)).total()
    elif mode=='lcs':
        last=[0]*(1+len(b))
        for c in a:
            nxt=[0]
            for i,d in enumerate(b):
                nxt.append(last[i]+1 if c==d else max(last[i+1],nxt[-1]))
            last=nxt
        overlap=last[-1]
    else:
        raise ValueError(mode)
    return Fraction(2*overlap,len(a)+len(b))


def optimal_orders(matrix,names):
    total=[matrix[0][j]+matrix[1][1-j] for j in (0,1)]
    return [k for k,s in zip([names,names[::-1]],total) if s==max(total)]


def matched(words,mode,r):
    matrix=[[normalized(v,w,mode) for w in words[:2]] for v in words[2:]]
    choices=[optimal_orders(matrix,r['refs'])]
    for row in matrix[2:]:
        best=max(row)
        options=[c for c,s in zip(r['refs'],row) if s==best]
        choices.append(options if best>=Fraction(1,4) else ['X'])
    predictions=[''.join(q) for q in product(*choices)]
    items=[scores(text,answers(text,r['stretch']),r) for text in predictions]
    return dict(sim=[[float(x) for x in row] for row in matrix],choices=choices,transcripts=predictions,
                score={k:sum(z[k] for z in items)/len(items) for k in items[0]})


def average_pair(a,b):
    return {k:(a[k]+b[k])/2 for k in a}


def combine():
    cases=read('cases.json')
    codes=read('codes.json')
    dense=read('continuous.json')
    with (ROOT/'decoded.csv').open() as fp:
        decoded={(r['id'],r['tag']):r for r in csv.DictReader(fp)}
    assert len(decoded)==384
    full=[]
    csvrows=[]
    for r,words,m in zip(cases,codes,dense,strict=True):
        assert r['id']==words['id']==m['id'] and r['gold']==answers(r['transcript'],r['stretch'])
        preds={}
        values={}
        base={}
        for tag,arm in r['arms'].items():
            v=decoded[r['id'],tag]
            tr=canon(v['transcript'],arm)
            ans=canon(v['answers'],arm)
            preds[arm]=dict(tag=tag,transcript=tr,answers=ans)
            values[arm]=scores(tr,ans,r)
        values['paired']=average_pair(values['song'],values['swap'])
        for key in ['song','mel']:
            for method in ['bag','lcs']:
                label=key+'_'+method
                base[label]=matched(words[key],method,r)
                values[label]=base[label]['score']
            opt=optimal_orders(m[key],r['refs'])
            values[key+'_dense']=dict(first=sum(v[0]==r['gold'][0] for v in opt)/len(opt))
        row={k:r[k] for k in ('id','panel','taxon','block','refs','stretch','transcript','gold')}
        rec=dict(**row,predictions=preds,scores=values,matchers=base)
        full.append(rec)
        for arm,p in preds.items():
            csvrows.append(dict(**row,arm=arm,tag=p['tag'],predicted_transcript=p['transcript'],
                                predicted_answers=p['answers'],**values[arm]))
    csvout('scored.csv',csvrows)
    save('joined.json',full)
    return full


def exact(group,arms=('song','swap')):
    strata=defaultdict(list)
    for r in group:
        strata[r['block'],r['refs']].append(r)
    total=Counter({0:1})
    observed=0
    for (_,names),items in sorted(strata.items()):
        assert len(items)==4 and sum(r['gold'][0]==names[0] for r in items)==2
        pred=[[r['predictions'][a]['answers'][0] for a in arms] for r in items]
        observed+=sum(sum(m==r['gold'][0] for m in p) for p,r in zip(pred,items))
        sub=Counter()
        for ids in combinations(range(4),2):
            n=sum(sum(m==names[int(i not in ids)] for m in p) for i,p in enumerate(pred))
            sub[n]+=1
        updated=Counter()
        for i,x in total.items():
            for j,y in sub.items():
                updated[i+j]+=x*y
        total=updated
    denominator=total.total()
    assert denominator==6**len(strata)
    top=sum(x for i,x in total.items() if i>=observed)
    return dict(observed=observed,denominator=denominator,upper=top,p=top/denominator,
                histogram={str(i):total[i] for i in sorted(total)})


def boot_matrix(rows,seed=91637):
    rng=np.random.default_rng(seed)
    out=np.zeros((20000,len(rows)))
    for src in ('crow','otter'):
        inds=[j for j,r in enumerate(rows) if r['taxon']==src]
        if inds:
            draws=rng.choice(inds,(len(out),len(inds)))
            for i in range(len(inds)):
                out[np.arange(len(out)),draws[:,i]]+=1
    assert np.all(out.sum(1)==len(rows))
    return out/len(rows)


def estimate(a,weights):
    x=np.asarray(a,dtype=float)
    return dict(mean=float(x.mean()),sum=float(x.sum()),n=len(x),ci=np.quantile(weights@x,[.025,.975]).tolist())


def pool(rows):
    weights=boot_matrix(rows)
    methods={}
    data={}
    for name,keys in rows[0]['scores'].items():
        methods[name]={}
        for k in keys:
            a=np.array([r['scores'][name][k] for r in rows])
            data[name,k]=a
            methods[name][k]=estimate(a,weights)
    deltas={}
    for a,b in [('paired','shuffle'),('paired','mel'),('paired','song_bag'),('paired','song_lcs'),
                ('paired','song_dense'),('song','swap'),('song','shuffle'),('song','mel'),
                ('song_dense','mel_dense'),('song_bag','mel_bag'),('song_lcs','mel_lcs')]:
        deltas[a+'_vs_'+b]={k:estimate(data[a,k]-data[b,k],weights)
                           for k in (*KEYS,'all','events','complete','after') if (a,k) in data and (b,k) in data}
    swap={}
    for k in (*KEYS,'all','complete'):
        a=data['song',k];b=data['swap',k]
        swap[k]=dict(both_right=int((a*b).sum()),both_wrong=int(((1-a)*(1-b)).sum()),
                     first_only=int((a*(1-b)).sum()),second_only=int((b*(1-a)).sum()))
        if k in KEYS:
            idx=KEYS.index(k)
            swap[k]['same_after_undo']=sum(r['predictions']['song']['answers'][idx]==r['predictions']['swap']['answers'][idx] for r in rows)
    return dict(n=len(rows),methods=methods,delta=deltas,name_swap=swap,exact=exact(rows))


def splits(rows):
    out={}
    for label in ['new','replay']:
        panel=[r for r in rows if r['panel']==label]
        out[label]=pool(panel)
        for src in ('crow','otter'):
            sample=[r for r in panel if r['taxon']==src]
            out[label+'_'+src]=pool(sample)
        masks={'named_stretch':lambda r:r['gold'][2]!='N','novel_stretch':lambda r:r['gold'][2]=='N' and r['stretch'] is not None,
               'none_stretched':lambda r:r['stretch'] is None,
               'unknown':lambda r:r['gold'][3]=='Y','all_known':lambda r:r['gold'][3]=='N',
               'one_back':lambda r:r['gold'][1] in 'DM','both_back':lambda r:r['gold'][1]=='B',
               'none_back':lambda r:r['gold'][1]=='N'}
        out[label]['subsets']={}
        for name,test in masks.items():
            sub=[r for r in panel if test(r)]
            if not sub: continue
            w=boot_matrix(sub)
            out[label]['subsets'][name]={a:{k:estimate([r['scores'][a][k] for r in sub],w) for k in (*KEYS,'events','all')}
                                         for a in ('paired','mel','shuffle','song_bag','song_lcs')}
    return out


def main():
    for name in ['locked','replies','decoded']:
        check(name+'.sha256')
    rows=combine()
    result=splits(rows)
    save('summary.json',result)
    for name,z in result.items():
        print(name,'n=',z['n'],'first-answer exact p',z['exact']['p'])
        for k,w in z['methods'].items():
            print(k,' '.join(f'{m}={w[m]["mean"]*100:.1f}' for m in (*KEYS,'all','events','complete','after','consistent') if m in w))
        print('first',z['name_swap']['first'])
        print('CI',z['methods']['paired']['first']['ci'])
        if name in ('new','replay'):
            for k,m in z['delta'].items():
                print(k,'first',np.round(np.array([m['first']['mean'],*m['first']['ci']])*100,2))
            for k,y in z['subsets'].items():
                a=y['paired']
                print(k,a['first']['n'],np.round([a[j]['mean'] for j in KEYS],3))


if __name__=='__main__':
    main()
