"""Reconstruct the two-prompt vote and pair it with simpler readouts by recording."""
import csv
import sys
from collections import Counter
import numpy as np
from scipy.stats import rankdata
from ask import load
from layout import ROOT, HOME, PRIOR, question_bank, check, save, jread, freeze

sys.path.insert(0,str(ROOT/'sparse'))
from grade import paired

NAMES = ['bird','amphibian','mammal','insect']


def mean(v,task):
    return float(np.mean([v[task==k].mean() for k in range(4)]))


def deltas(main,comp,y,task):
    a,b = main==y,comp==y
    counts = []
    for j in range(4):
        mask = task==j
        aa,bb = a[mask],b[mask]
        counts.append(dict(n=int(mask.sum()),correct=int(aa.sum()),other=int(bb.sum()),
                           won=int((aa & ~bb).sum()),lost=int((bb & ~aa).sum()),
                           common_error=int((~aa & ~bb).sum())))
    return counts


def band(four,one,y,task):
    # The decision of each row changes at most once under convex averaging.
    # Inspect all open intervals of mixing weights between 1/3 and 2/3.
    denominator = four-one
    crossing = np.divide(-one,denominator,out=np.zeros_like(one),where=denominator!=0)
    knots = np.unique(np.r_[1/3,crossing[(crossing>1/3)&(crossing<2/3)],2/3])
    x = np.r_[knots[0],(knots[:-1]+knots[1:])/2,knots[-1]]
    values = np.array([mean((w*four+(1-w)*one>0)==y,task) for w in x])
    return dict(open_intervals=len(knots)-1,min_score=float(values.min()),max_score=float(values.max()),
        fixed={str(w):mean((w*four+(1-w)*one>0)==y,task) for w in [.25,1/3,.4,.5,.6,2/3,.75]})


def main():
    for path in [HOME/'offset.sha256',HOME/'scores.sha256',HOME/'inputs.sha256']:
        check(path)
    turns = load(HOME/'responses.jsonl')
    target = jread(HOME/'offset.json')['average']
    probabilities = jread(HOME/'probabilities.json')
    _,lookup = question_bank()
    source = {i:s for s,d in lookup.items() for ids in d.values() for i in ids}
    with (HOME/'individual.csv').open() as f:
        cases = list(csv.DictReader(f))
    def labels(k):
        return np.array([int(r[k]) for r in cases])
    group,task,gold = labels('source'),labels('group'),labels('gold')
    values = np.array([probabilities[source[r['uid']]] for r in cases])
    acoustic = values[np.arange(len(cases)),task]-PRIOR[task]
    np.testing.assert_array_equal(acoustic>0,labels('arithmetic'))
    votes = {}
    for name in ['four','one']:
        logits = np.array([turns[r['uid'],name]['logits'] for r in cases])
        votes[name]=logits[:,1]-logits[:,0]
        np.testing.assert_array_equal(votes[name]>0,labels(name))
    margin = (votes['four']+votes['one'])/2
    assert not np.any(margin==0)
    combined = (margin>0).astype(int)
    assert target['correct']==int((combined==gold).sum())
    choices = {'average':combined}
    for name in ['four','one','arithmetic','registry','original']:
        choices[name]=labels(name)
    stats = paired({k:x==gold for k,x in choices.items()},task,group)
    assert stats['average']['score']==target['score']
    for key,v in choices.items():
        item = stats[key]
        item['tasks']=deltas(combined,v,gold,task)
        item['fixes']=int(((combined==gold)&(v!=gold)).sum())
        item['spoils']=int(((combined!=gold)&(v==gold)).sum())
        print(key,item['fixes'],item['spoils'],item['primary_minus'],item['diff_interval'])
    assert len(set(group))==len(lookup)==3733
    multiple = np.array([len(lookup[source[r['uid']]])>1 for r in cases])
    subgroup = {}
    for tag,sel in [('multiple',multiple),('one',~multiple)]:
        subgroup[tag] = dict(n=int(sel.sum()),counts=np.bincount(task[sel],minlength=4).tolist())
        for name,v in choices.items():
            scores = []
            for g in range(4):
                idx = (task==g)&sel
                scores.append(float((v[idx]==gold[idx]).mean()) if idx.any() else None)
            subgroup[tag][name] = scores
    columns = []
    for i,r in enumerate(cases):
        columns.append(dict(uid=r['uid'],task=NAMES[task[i]],source=r['source'],gold=int(r['gold']),
                    four=votes['four'][i],one=votes['one'][i],margin=margin[i],answer=combined[i],
                    arithmetic=r['arithmetic'],registry=r['registry'],confidence=acoustic[i]))
    with (HOME/'ensemble.csv').open('w',newline='') as fp:
        c=csv.DictWriter(fp,fieldnames=list(columns[0]))
        c.writeheader()
        c.writerows(columns)
    sensitivity = band(votes['four'],votes['one'],gold,task)
    print('mixing',sensitivity)
    info = dict(comparisons=stats,subgroups=subgroup,mixing=sensitivity,
                min_abs_margin=float(abs(margin).min()),disagree=int(np.sum(choices['four']!=choices['one'])))
    save(HOME/'ensemble.json',info)
    freeze(HOME/'ensemble.sha256',[HOME/'ensemble.py',HOME/'ensemble.json',HOME/'ensemble.csv',
              HOME/'inputs.sha256',HOME/'scores.sha256',HOME/'offset.sha256'])


if __name__=='__main__':
    main()
