"""Post hoc tests with exactly the masked hypotheses and prior-only logits already on disk."""
import csv
from collections import Counter
from functools import lru_cache
import numpy as np
from common import ROOT, jread, rank, save, freeze, check
from interpreter import A, LEVELS, answers, mapping, sci_names, relation, blocked, PI, BI
from metrics import boot_means, csvout


@lru_cache(maxsize=None)
def relatives(level, name):
    return 3. ** relation(level, name)


def bands(data):
    return np.quantile(data, [.025,.975], axis=0).T.tolist()


def audit(level, outputs, registry, groups):
    filename = 'unseen-' + level + '-sci'
    rows = list(csv.DictReader((A / 'reports' / (filename+'.csv')).open()))
    metadata = jread(A / (filename + '.json'))
    classes = sci_names(level)
    key = {s:i for i,s in enumerate(classes)}
    assert set(key)=={r['reference'] for r in rows}
    names = [tuple(q) for q in groups]
    assert all(len(q)==3 and not blocked(level).intersection(q) for q in names)
    rev = {s:i for i,s in enumerate(names)}
    count = len(classes)
    logits = mapping(outputs, 'proxy-'+level, len(names)+1, classes)
    prior = logits[:, -1:, :]
    language = logits[:, :-1, :].mean(axis=0)
    corrected = (logits[:, :-1, :] - prior).mean(axis=0)
    tax = np.stack([np.mean([relatives(level, n) for n in group], axis=0) for group in names])
    best = tax == tax.max(axis=1, keepdims=True)
    tie_order = sorted(range(count), key=lambda j:rank('ambiguity',classes[j]), reverse=True)
    fixed = np.array(tie_order)[best[:,tie_order].argmax(axis=1)]
    methods = dict(original=language.argmax(1), centered=corrected.argmax(1),
        first=logits[0,:-1].argmax(1),second=logits[1,:-1].argmax(1),
        taxonomy=fixed, joint=(language+np.log(tax)).argmax(1),
        joint_centered=(corrected+np.log(tax)).argmax(1),
        tiebreak=np.where(best,language,-np.inf).argmax(1))

    def select(r):
        x = metadata[r['key']]
        assert r['signal'] == x['audio']
        lookup = registry[str(x['rate'])+'_'+x['audio']]
        return rev[tuple(lookup['proxies'])]

    indexes = np.array([select(r) for r in rows])
    ids = sorted({r['signal'] for r in rows},key=lambda s:rank('name-negative',s))
    successor = dict(zip(ids,ids[1:]+ids[:1],strict=True))
    lookup = {r['signal']:i for r,i in zip(rows,indexes)}
    other = np.array([lookup[successor[r['signal']]] for r in rows])
    y = np.array([key[r['reference']] for r in rows])
    choices = {k: v[indexes] for k,v in methods.items()}
    assert [classes[v] for v in choices['original']] == [r['scored_masked_lm'] for r in rows]
    assert [classes[v] for v in methods['original'][other]] == [r['scored_other_masked_lm'] for r in rows]
    yhat = {k:(v==y).astype(float) for k,v in choices.items()}
    shifted = {k:(v[other]==y).astype(float) for k,v in methods.items()}
    yhat['ties_expected'] = best[indexes,y] / best[indexes].sum(1)
    shifted['ties_expected'] = best[other,y] / best[other].sum(1)
    hit = np.column_stack(list(yhat.values()))
    totals = np.bincount(y)
    rates = np.zeros((count,hit.shape[1]))
    np.add.at(rates,y,hit)
    rates /= totals[:,None]
    draws = boot_means(hit,y,seed=109025)
    equal_draws = boot_means(rates,seed=109025)
    stats = dict(n=len(rows),species=count,agreement=float(np.mean(choices['first']==choices['second'])),
        tie_rate=float(np.mean(best[indexes].sum(1)>1)), methods={}, paired={})
    present = np.array([classes[t] in PI or classes[t] in BI for t in y])
    for i,k in enumerate(yhat):
        z = yhat[k]
        class_success = np.bincount(y, weights=z)
        stats['methods'][k] = dict(micro=float(z.mean()), macro=float(rates[:,i].mean()),
            micro_ci=bands(draws[:,i]), macro_ci=bands(equal_draws[:,i]),
            mismatched=float(shifted[k].mean()), top_two=float(np.sort(class_success)[-2:].sum()/max(1.,z.sum())),
            concentrated=float(np.bincount(choices[k]).max()/len(z)) if k in choices else None,
            strata={name:dict(n=int(index.sum()),classes=int(len(set(y[index]))),
                              accuracy=float(z[index].mean()) if index.any() else None)
                    for name,index in [('seen_name',present),('no_name',~present)]})
    for a,b in [('centered','original'),('tiebreak','taxonomy'),('tiebreak','ties_expected'),
                ('joint','taxonomy'),('joint_centered','taxonomy'),('joint_centered','original')]:
        p,q = [list(yhat).index(k) for k in [a,b]]
        stats['paired'][a+'-minus-'+b] = dict(micro=float((hit[:,p]-hit[:,q]).mean()),
            macro=float((rates[:,p]-rates[:,q]).mean()),micro_ci=bands(draws[:,p]-draws[:,q]),
            macro_ci=bands(equal_draws[:,p]-equal_draws[:,q]))
    per = [dict(level=level,species=s,n=int(totals[v]),in_vocabulary=int(s in PI or s in BI),
                **{k:float(rates[v,i]) for i,k in enumerate(yhat)}) for v,s in enumerate(classes)]
    print(level, len(rows), count, {k:(round(z['micro'],3),round(z['macro'],3))
                        for k,z in stats['methods'].items()})
    return stats, per


def main():
    check(A/'scores.sha256')
    check(A/'neighbors/answers.sha256')
    outputs = answers(A/'neighbors')
    registry, groups = jread(A/'named.json'), jread(A/'proxy.json')
    all_data, table = {}, []
    for lev in LEVELS:
        result, rows = audit(lev,outputs,registry[lev],groups[lev])
        all_data[lev]=result
        table.extend(rows)
    save(A/'calibration.json',all_data)
    csvout(A/'by-species.csv',table)
    freeze(A/'calibration.sha256',[A/'scores.sha256',A/'neighbors/answers.sha256',A/'calibration.json',
            A/'by-species.csv',ROOT/'docs/proxy-audit.md',A/'calibrate.py',ROOT/'metrics.py'])


if __name__ == '__main__':
    main()
