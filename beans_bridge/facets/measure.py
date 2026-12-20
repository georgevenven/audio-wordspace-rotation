"""Compare methods and arithmetic after freezing all replies."""
import csv
import numpy as np

from common import ROOT, check, freeze, jread, save
from turns import F,FULL,SMALL,METHODS,existing
from metrics import csvout, compare


def observations():
    replies = existing(F/'outputs.jsonl')
    source = jread(F/'inputs.json')
    with (ROOT/'question/paired.csv').open() as f:
        before = {(r['domain'],r['id'],r['encoder']):r for r in csv.DictReader(f)}
    keys = [(g,k) for g,k,e in before if e=='pooled']
    assert len(set(keys))==640
    for g,k in keys:
        first = before[g,k,'pooled']
        alt = before[g,k,'timbre']
        assert first['truth']==alt['truth']
        y = int(first['truth'])
        for method in METHODS:
            r = dict(domain=g,id=k,encoder=method,truth=y,duplicate=int(first['duplicate']),
                     group=first['group'],pooled=int(first['rigid_complete']),
                     timbre=int(alt['rigid_complete']),pooled_exact=int(first['nearest']),
                     timbre_exact=int(alt['nearest']))
            for a in FULL:
                if method!='mixed' and a not in SMALL:
                    r[a]=None
                    continue
                key = (g,k,method,a)
                old = source.pop('/'.join(key))
                z = replies.pop(key)
                assert z['slot_sha']==old['sha'] and old['order']==z['order']
                assert r.setdefault('nearest',old['nearest'])==old['nearest']
                a1 = z['prediction']
                if a1>=0:
                    assert z['piece']==z['order'][a1] and z['top']==z['choices'][a1] and 'next_token' in z
                r[a] = a1 if z.get('stopped') else -1
            yield r
    assert not replies and not source


def assess(rows,method):
    y = np.array([r['truth'] for r in rows])
    keys = FULL if method=='mixed' else SMALL
    names = [*keys,'nearest','pooled','timbre','pooled_exact','timbre_exact']
    group = [r['group'] for r in rows]
    pred = {k:np.array([r[k] for r in rows]) for k in names}
    exact = pred['nearest']==y
    scores = compare({a:pred[a]==y for a in names},'rigid',group)
    arithmetic = compare({a:pred[a]==y for a in ['nearest','pooled_exact','timbre_exact']},'nearest',group)
    agreement = compare({a:pred[a]==pred['nearest'] for a in keys},'rigid',group)
    return dict(n=len(rows),groups=len(set(group)),complete={a:int(sum(pred[a]>=0)) for a in keys},
                scores=scores,arithmetic=arithmetic,agreement=agreement,
                same_after_rebinding=int(sum((pred['rigid']==pred['remap'])&(pred['rigid']>=0))) if method=='mixed' else None)


def main():
    for p in [F/'outputs.sha256',ROOT/'question/scores.sha256']:
        check(p)
    rows = list(observations())
    results = {}
    for m in METHODS:
        allrows = [r for r in rows if r['encoder']==m]
        tables = {g:[r for r in allrows if r['domain']==g] for g in ('crow','otter','unseen','zebra')}
        paper = [r for r in allrows if r['domain']!='zebra']
        tables.update(paper=paper,distinct=[r for r in paper if not r['duplicate']])
        assert len(paper)==600 and len(tables['distinct'])==598
        results[m]={s:assess(v,m) for s,v in tables.items()}
        values = results[m]['paper']
        assert values['scores']['pooled']['right']==406 and values['scores']['timbre']['right']==403
        print(m,{k:q['right'] for k,q in values['scores'].items()},'agreement',values['agreement']['rigid']['right'])
        print({k:[b['scores'][a]['right'] for a in ['rigid','translated','nearest']] for k,b in results[m].items()})
    csvout(F/'paired.csv',rows)
    save(F/'scores.json',results)
    freeze(F/'scores.sha256',[F/'scores.json',F/'paired.csv',F/'outputs.sha256',ROOT/'question/scores.sha256'])


if __name__=='__main__':
    main()
