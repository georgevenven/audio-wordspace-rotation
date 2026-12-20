"""Matched-position recurrence AUC. Only the report path opens the reference."""
import sys
import numpy as np
from hold import (HERE, STORE, ROOT, NEW, GROUPS, I, K, pairs, groups_for, hashfile, check,
                  freeze, jread, save, dataset, placement)
from acoustic_match import frames, auc
from summaries import compare
from metrics import csvout

NAMES = [f'{s}_{field}_{g}' for s in ('intact','changed')
         for field in ('dots','prob') for g in GROUPS] + ['cosine']


def only_isolated(group):
    same = group[:-1] == group[1:]
    return ~(np.r_[False,same] | np.r_[same,False])


def score(scores, group, reference):
    a, b = pairs(group)
    assert scores.shape == (len(NAMES),len(a))
    ids, kinds = frames(reference)
    lag = a-b
    isolated = only_isolated(group)
    valid = ((ids[a]>=0) & (ids[b]>=0) & (ids[a]!=ids[b]) & (lag>=40) & (lag<=700))
    positive = kinds[a] == kinds[b]
    index = np.flatnonzero(valid)
    # Iterating over all pairs for every lag would be quadratic.
    order = index[np.argsort(lag[index],kind='stable')]
    breaks = np.flatnonzero(np.diff(lag[order]))+1
    results = {name:[] for name in ('main','same_pass','isolated')}

    def one(ix, name):
        y = positive[ix]
        n = int(y.sum())
        m = len(ix)-n
        if min(n,m) < 5:
            return
        value = scores[:,ix]
        results[name].append((n,m,auc(value,y)))
        if name != 'main':
            return
        # Each exact lag has equal weight. Within a lag use all comparable same-pass pairs.
        sums = np.zeros(len(NAMES))
        weight = u = v = 0
        witness = group[a[ix]]
        for g in range(K):
            keep = witness == g
            positives = int(y[keep].sum())
            others = int(keep.sum())-positives
            if min(positives,others) == 0:
                continue
            w = positives*others
            sums += w*auc(value[:,keep],y[keep])
            u += positives
            v += others
            weight += w
        if weight:
            results['same_pass'].append((u,v,sums/weight))

    for part in np.split(order, breaks):
        one(part,'main')
        one(part[isolated[a[part]] & isolated[b[part]]],'isolated')
    rows = {}
    for mode, blocks in results.items():
        means = np.mean([z for _,_,z in blocks],axis=0).tolist() if blocks else [None]*len(NAMES)
        rows[mode] = dict(lags=len(blocks), n_pos=sum(x[0] for x in blocks),
                          n_neg=sum(x[1] for x in blocks), **dict(zip(NAMES,means,strict=True)))
    return rows


def process(c, src, capture, reference):
    path = STORE/(c+'.npy')
    assert hashfile(path) == capture[c]['sha']
    measure = np.load(path)
    group = groups_for(c)[0]
    a,b = pairs(group)
    v = placement(c,src,'full')
    v /= np.linalg.norm(v,axis=1,keepdims=True)
    cosine = (v@v.T)[a,b]
    z = np.vstack([measure.reshape(-1,len(a)), cosine])
    return score(z,group,reference)


def summarize(rows,meta):
    results = {}
    for name in ('main','same_pass','isolated'):
        items = {r['clip']:r for r in rows if r['mode']==name and r['lags']}
        averages = {field:float(np.mean([r[field] for r in items.values()])) for field in NAMES} if items else {}
        totals = {field:sum(v[field] for v in items.values()) for field in ('lags','n_pos','n_neg')}
        differences = {}
        for kind in ('dots','prob'):
            changes = {}
            for g in GROUPS:
                tag = kind+'_'+g
                changes[g] = {c:v['intact_'+tag]-v['changed_'+tag] for c,v in items.items()}
                differences[tag] = compare(changes[g],meta)
            differences[kind+'_specific'] = compare({c:x-changes['matched'][c]
                                                    for c,x in changes['selected'].items()},meta)
        results[name] = dict(n=len(items),totals=totals,clip_means=averages,paired=differences)
    return results


def report():
    check(HERE/'capture.sha256')
    check(NEW/'reference.sha256')
    clips = dataset()
    capture = jread(HERE/'capture.json')
    source = jread(NEW/'representations.json')
    truths = jread(NEW/'reference.json')['clips']
    rows = []
    for n,c in enumerate(clips,1):
        data = process(c,source,capture,truths[c]['ref'])
        rows.extend(dict(clip=c,mode=k,bird=clips[c]['bird'],species=clips[c]['dataset'],**v)
                    for k,v in data.items())
        print(n,c,data['main']['lags'])
    info = summarize(rows,clips)
    all_trials = [v for z in capture.values() for v in z['info']]
    info['capture'] = dict(passes=len(all_trials),worst_reconstruction=max(r['worst'] for r in all_trials),
        maximum_replay_error=max(v.get('replay',0) for v in all_trials),
        first_layer_maximum=max(v.get('first_layer_error',0) for v in all_trials))
    print(info['capture'])
    for k in ('main','same_pass','isolated'):
        print(k,info[k]['paired']['dots_selected'])
    p,q = HERE/'scores.csv', HERE/'summary.json'
    csvout(p,rows)
    save(q,info)
    freeze(HERE/'results.sha256', [p,q,HERE/'capture.sha256',NEW/'reference.sha256'])


def test():
    truth = [(float(t),float(t+91),str(j%5)) for j,t in enumerate(range(0,4900,110))]
    group = groups_for('simulated')[0]
    a,b = pairs(group)
    _,t = frames(truth)
    right = (t[a] == t[b]).astype(float)
    z = np.repeat(right[None],len(NAMES),axis=0)
    z[8] = 1-z[0]
    z[2] = 0
    for mode,row in score(z,group,truth).items():
        assert row['lags']>0
        assert row['intact_dots_selected'] == 1
        assert row['changed_dots_selected'] == 0
        assert row['intact_dots_random'] == .5
        print(mode,row['lags'],row['n_pos'],row['n_neg'])
    assert all(v['lags']==0 for v in score(z,group,[]).values())


if __name__ == '__main__':
    {'test':test,'report':report}[sys.argv[1]]()
