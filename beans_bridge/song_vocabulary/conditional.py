"""Permutation test restricted to events sharing a nearest input token."""
from collections import Counter, defaultdict
from itertools import combinations, permutations
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scan import F, NEW, ROOT, jread, freeze, check, save, H, hashfile, dataset
from questions import positions
from scores import temporal, judge
from summaries import compare
from evaluation import f1
from metrics import csvout

PREVIOUS = ('direction','primary','honest','repeat','control','length','constant','ward')
SNAPPED = ('token','scaled','span','remainder')
B = 9999


def shuffled(c, types, b=B):
    """Element 0 is the identity. Each later row is a legal independent reassignment."""
    rng = np.random.default_rng(int(H('within-nearest-token-v1/'+c)[:16],16))
    assignment = np.broadcast_to(np.arange(len(types),dtype=np.int16), (b+1,len(types))).copy()
    for category in np.unique(types):
        members = np.flatnonzero(types==category)
        if len(members)>1:
            assignment[1:,members] = rng.permuted(assignment[1:,members],axis=1)
    assert (types[assignment]==types).all()
    return assignment


def score_rows(y, humans, n_ref, mappings, matches):
    """Optimal one-to-one renaming for every distinct paired contingency table."""
    count = len(mappings)
    if not matches:
        return np.full(count, f1(0,len(y),n_ref))
    rows = np.asarray(list(matches))
    ref = np.array([humans[matches[i]][2] for i in rows])
    _, codes = np.unique(ref,return_inverse=True)
    label = {}
    values = np.array([-1 if s is None else label.setdefault(s,len(label)) for s in y],int)
    if not label:
        return np.zeros(count)
    p = values[mappings[:,rows]]
    classes = len(label)
    if (p==p[0]).all():
        p = p[:1]
        indexes = np.zeros(count,int)
    else:
        p, indexes = np.unique(p,axis=0,return_inverse=True)
    n = int(max(codes)+1)
    scores = np.empty(len(p))
    for i,t in enumerate(p):
        # Column zero holds missing assignments. It is never eligible for matching.
        matrix = np.bincount((classes+1)*codes+t+1,minlength=n*(classes+1))
        matrix = matrix.reshape(n,classes+1)[:,1:]
        take = linear_sum_assignment(matrix,maximize=True)
        scores[i] = f1(int(matrix[take].sum()),len(y),n_ref)
    return scores[indexes.ravel()]


def pairs(n):
    return n*(n-1)//2


def within(labels, bins, hits, reference):
    stats = Counter()
    exact = 0.
    for code, size in Counter(bins.tolist()).items():
        all_rows = np.flatnonzero(bins==code)
        if size < 2:
            continue
        stats['duplicated_rows'] += size
        stats['bins'] += 1
        rows = [i for i in all_rows if i in hits]
        if len(rows)<2:
            continue
        human = [reference[hits[i]][2] for i in rows]
        generated = [labels[i] if labels[i] is not None else ('missing',int(i)) for i in rows]
        pos = sum(pairs(n) for n in Counter(human).values())
        named = sum(pairs(n) for n in Counter(generated).values())
        both = sum(pairs(n) for n in Counter(zip(human,generated)).values())
        n = pairs(len(rows))
        stats['matched_bins'] += 1
        stats['mixed_reference'] += int(pos<n)
        stats['mixed_letters'] += int(named<n)
        stats['informative'] += int(0<pos<n and 0<named<n)
        stats['pairs'] += n
        stats['same_truth'] += pos
        stats['same_letter'] += named
        stats['same_both'] += both
        exact += pos*named/n
    fields = ('duplicated_rows','bins','matched_bins','mixed_reference','mixed_letters','informative',
              'pairs','same_truth','same_letter','same_both')
    return {**{k:stats[k] for k in fields},'expected_both':exact}


def grade(c, bins, candidate, metadata, ref, include, comparison):
    v = candidate
    raw = ref['ref']
    times = [a[:2] for a in v['ward']['units']]
    n = len(times)
    assert n==len(bins)
    match = temporal(times,raw)[0]
    assignment = shuffled(c,bins)
    results = {}
    for name in include:
        if name=='nearest':
            y = bins.tolist()
        elif name=='ward':
            y = [z[2] for z in v['ward']['units']]
        else:
            y = v[name]['labels']
        assert len(y)==n
        if name!='nearest':
            assert [[*t,s] for t,s in zip(times,y,strict=True) if s is not None]==v[name]['units']
        samples = score_rows(y,raw,len(raw),assignment,match)
        cov = comparison.get((c,name))
        if cov is None and name!='nearest':
            cov = judge(name,v[name],ref)['joint_f1']
        elif name=='nearest':
            cov = float(samples[0])
        if not ref['overlaps']:
            assert abs(samples[0]-cov)<1.e-10
        expectation = float(np.mean(samples[1:]))
        data = dict(clip=c,bird=metadata['bird'],species=metadata['dataset'],method=name,
                    n=n,n_ref=len(raw),given=float(cov),observed=float(samples[0]),
                    expectation=expectation,change=float(samples[0]-expectation),
                    moves=bool(np.ptp(samples)>1.e-10),**within(y,bins,match,raw))
        results[name] = (samples,data)
    return results


def summarize(rows, samples, meta):
    counts = ['n','n_ref','duplicated_rows','bins','matched_bins','mixed_reference','mixed_letters',
              'informative','pairs','same_truth','same_letter','same_both','expected_both']
    total = {k:sum(r[k] for r in rows) for k in counts}
    total['changed_grading'] = sum(abs(r['given']-r['observed'])>1.e-10 for r in rows)
    total['changes_possible'] = sum(r['moves'] for r in rows)
    average = np.mean(samples,axis=0)
    orig = float(average[0])
    null = average[1:]
    n = int((null>=orig-1.e-10).sum())
    paired = compare({r['clip']:r['change'] for r in rows},meta)
    return dict(totals=total, observance=orig, expected=float(np.mean(null)),
                null95=np.quantile(null,[.025,.975]).tolist(), maximum=float(max(null)),
                at_least=n, randomizations=len(null), p=(1+n)/(1+len(null)), paired=paired)


def analyze(snap):
    deps = [F/'conditional.sha256', F/'geometry.sha256', NEW/'grade-audit.sha256']
    if snap:
        deps.append(F/'scores.sha256')
    for p in deps:
        check(p)
    source = jread(F/'measurements.json')
    data = jread(NEW/'calls.json')
    grades = {(r['clip'],r['method']):r['joint_f1'] for r in jread(NEW/'grades.json')}
    refs = jread(NEW/'reference.json')['clips']
    meta = dataset()
    estimates = jread(F/'estimates.json') if snap else {}
    methods = (*PREVIOUS,'nearest',*SNAPPED) if snap else (*PREVIOUS,'nearest')
    grouped = defaultdict(list)
    values = defaultdict(list)
    for c, inputs in data.items():
        path = F/(c+'.npz')
        assert source[c]['sha']==hashfile(path)
        with np.load(path) as z:
            bins = z['full_id'][1000:]
        joined = dict(inputs,**estimates.get(c,{}))
        records = grade(c,bins,joined,meta[c],refs[c],methods,grades)
        for name,(samples,row) in records.items():
            grouped[name].append(row)
            values[name].append(samples)
        print(c,len(grouped['primary']))
    summary = {}
    output = []
    for key in methods:
        output.extend(grouped[key])
        s = summarize(grouped[key],values[key],meta)
        summary[key] = s
        print(key, *[round(s[t],5) for t in ('observance','expected','p')], s['totals']['informative'])
    assert summary['nearest']['totals']['changes_possible']==0
    if snap:
        prior = jread(F/'within.json')
        assert all(summary[k]==v for k,v in prior.items())
        deps.append(F/'within.sha256')
    stem = 'within-final' if snap else 'within'
    p, q = F/(stem+'.json'),F/(stem+'.csv')
    save(p,summary)
    csvout(q,output)
    freeze(F/(stem+'.sha256'),[p,q,*deps])


def self_check():
    # Exhaust all 12 orders. The fifth event is missing. Its place stays in the denominator.
    symbols = np.array([15,15,15,18,18])
    true = [[i*20,i*20+15,t] for i,t in enumerate(['A','A','B','C','C'])]
    y = ['Y','Y','X','Y',None]
    orders = np.array([a+b for a in permutations(range(3)) for b in permutations(range(3,5))])
    match = dict(enumerate(range(5)))
    values = score_rows(y,true,5,orders,match)
    brute = []
    for order in orders:
        swapped = [y[i] for i in order]
        brute.append(max(sum(s is not None and dict(zip('XY',p))[s]==r[2]
                             for r,s in zip(true,swapped)) for p in permutations('ABC',2))/5)
    np.testing.assert_allclose(brute,values)
    for j,c in enumerate(['test','simulation']):
        bins = shuffled(c,symbols)
        assert (bins[0]==range(5)).all()
        scores = score_rows(y,true,5,bins,match)
        assert abs(np.mean(scores[1:])-np.mean(brute))<.015
    counts = within(y,symbols,match,true)
    assert counts['pairs']==4 and counts['same_both']==1 and counts['informative']==1
    assert abs(counts['expected_both']-1/3)<1.e-10
    assert (score_rows([None]*5,true,5,bins,match)==0).all()
    print('All 12 legal permutations reproduced, including a missing event.')


def register():
    parents = [F/'protocol.sha256',NEW/'grade-plan.sha256']
    for p in parents:
        check(p)
    assert not (NEW/'reference.json').exists()
    freeze(F/'conditional.sha256',[*parents,ROOT/'docs/song-within-word.md', F/'conditional.py'])


if __name__=='__main__':
    self_check()
    if 'plan' in sys.argv:
        register()
    else:
        analyze('final' in sys.argv)
