"""Explore how recurring anonymous symbols affect the model's choice of words."""
from itertools import combinations, groupby
from pathlib import Path
from collections import Counter
import csv
import json
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from prompts import read, shuffle_word

REPEATS = set('repeat repeats repeated repeatedly repeating repetitive repetitively repetition repetitions'.split())
METHODS = ['song_letters','mixed_time','mel_letters']
MATCHES = ['recurrence','shorter','no_series','length']


def returns(code):
    return sum(1 for _ in groupby(code)) - len(set(code))


def pair_scores(case,metric,method):
    if metric=='length':
        target = [len(d) for d in case['words']]
    else:
        target = case['narrow' if metric=='no_series' else 'marked']
    totals = Counter()
    for i,j in combinations(range(4),2):
        if target[i]==target[j]:
            continue
        if target[j]>target[i]:
            i,j=j,i
        if metric=='shorter' and len(case['words'][i])>len(case['words'][j]):
            continue
        totals['eligible']+=1
        for view in ['astra','gold']:
            key = case['keys'][method if view=='astra' else 'gold']
            a,b = (case['counts'][method][key.index('ABCD'[p])] for p in [i,j])
            totals[view] += (1.0 if a>b else .5 if a==b else 0)
            totals[view+'_ties']+=int(a==b)
    return [totals[k] for k in ['eligible','astra','gold','astra_ties','gold_ties']]


def move_scores(case):
    wins=ties=moved=total=0
    for i,selected in enumerate(case['marked']):
        if not selected:
            continue
        total+=1
        old,new=(case['keys'][m].index('ABCD'[i]) for m in METHODS[:2])
        if old==new:
            continue
        moved+=1
        delta=[b-a for a,b in zip(case['counts']['song_letters'],case['counts']['mixed_time'])]
        wins+=int(delta[new]>delta[old])
        ties+=int(delta[new]==delta[old])
    return [moved,wins+.5*ties,ties,total]


def summarize(rows,idx):
    a=np.asarray(rows)
    raw=a.sum(0)
    draws=a[idx].sum(1)
    draws=draws[draws[:,0]>0]
    assert len(draws)>19900
    def interval(values):
        return np.quantile(values,[.025,.975]).tolist()
    info=dict(denominator=int(raw[0]),groups=int(np.count_nonzero(a[:,0])),credit=float(raw[1]),
              fraction=float(raw[1]/raw[0]),ci=interval(draws[:,1]/draws[:,0]))
    if len(raw)==4:
        info.update(ties=int(raw[2]),marked=int(raw[3]))
    else:
        info.update(gold_credit=float(raw[2]),gold_fraction=float(raw[2]/raw[0]),
                    gold_ci=interval(draws[:,2]/draws[:,0]),ties=int(raw[3]),gold_ties=int(raw[4]),
                    diff=float((raw[1]-raw[2])/raw[0]),diff_ci=interval((draws[:,1]-draws[:,2])/draws[:,0]))
    return info


def get_cases():
    records=list(csv.DictReader((ROOT/'language.csv').read_text().splitlines()))
    cases=[]
    for i,(r,d,s) in enumerate(zip(records,read('descriptions.json'),read('symbols.json'),strict=True)):
        assert r['case']==s['case']
        codes=s['song']['codes']
        shuffled=[shuffle_word(word,r['case']+str(j)) for j,word in enumerate(codes)]
        words=[set(re.findall(r'\w+',v.lower())) for v in d]
        narrow=[bool(w & REPEATS) for w in words]
        marked=[u or 'series' in w for u,w in zip(narrow,words)]
        values=[codes,shuffled,s['mel']['codes']]
        counts={m:[returns(v) for v in z] for m,z in zip(METHODS,values)}
        cases.append(dict(n=i+1,source=r['source'],words=d,marked=marked,narrow=narrow,
                          counts=counts,keys={k:r[k] for k in METHODS+['gold']}))
    assert len(cases)==72 and all(len(q['words'])==4 for q in cases)
    return cases


def main():
    assert [returns(s) for s in ('aaaBBaaa','ababa','aabbcc')]==[1,3,0]
    cases=get_cases()
    rng=np.random.default_rng(218731)
    draws=[]
    for src in ['inaturalist','xeno-canto']:
        ix=[i for i,c in enumerate(cases) if c['source']==src]
        assert len(ix)==36
        draws.append(rng.choice(ix,size=(20000,len(ix))))
    idx=np.concatenate(draws,axis=1)
    results={}
    for metric in MATCHES:
        results[metric]={}
        for method in METHODS:
            z=summarize([pair_scores(c,metric,method) for c in cases],idx)
            results[metric][method]=z
            print(metric,method,z['groups'],z['denominator'],'Astra %.1f key %.1f Δ %.1f [%.1f,%.1f]'%tuple(100*x for x in [z['fraction'],z['gold_fraction'],z['diff'],*z['diff_ci']]))
    results['moves']=summarize([move_scores(c) for c in cases],idx)
    print('Moves:',results['moves'])
    (ROOT/'patterns.json').write_text(json.dumps(dict(results=results,cases=cases),indent=1,ensure_ascii=False,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
