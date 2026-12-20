"""Score complete unconstrained answers and compare to arithmetic after inference."""
import csv

import numpy as np

from common import ROOT, check, jread, save, freeze
from metrics import csvout, boot_means
from play_full import existing, N, ARMS, F


def labels():
    with (ROOT/'question/paired.csv').open() as f:
        for r in csv.DictReader(f):
            if r['encoder'] in ('song','pooled'):
                yield (r['encoder'],r['domain'],r['id']),r['group'],int(r['truth']),int(r['duplicate']),int(r['nearest'])
    with (ROOT/'compass/scored.csv').open() as f:
        for r in csv.DictReader(f):
            yield ('hubert','speech',r['item']),r['group'],int(r['truth']),1-int(r['first']),int(r['nearest'])


def joined():
    output = existing(F/'answers.jsonl')
    index = jread(F/'inputs.json')
    for k,group,y,duplicate,previous in labels():
        item = output.pop(k)['arms']
        info = index.pop('/'.join(k))
        order = info['inputs']['order']
        record = info['diagnostic']
        assert record['nearest']['center']==previous
        r = dict(series=k[0],domain=k[1],id=k[2],group=group,truth=y,duplicate=duplicate,
                 order=order,retained=record['retained'],raw_cosine=record['nearest']['raw'],
                 centered_cosine=record['nearest']['center'])
        assert list(item)==ARMS
        for t,d in item.items():
            assert d['slot_sha']==info['inputs']['slots'][t] and d['order']==order and d['style']=='knn'
            p = d['prediction']
            assert d['forced']==np.argmax(d['logits']) and -1<=p<4
            if p>=0:
                assert d['piece']==order[p] and d['top']==d['choices'][p]
                assert 'stopped' in d and 'next_token' in d
            else:
                assert d['top'] not in d['choices']
            r.update({t:p if d.get('stopped') else -1,t+'_first':p,t+'_mass':d['mass'],t+'_forced':d['forced']})
        yield r
    assert not output and not index


def summarize(rows):
    def col(t):
        return np.array([r[t] for r in rows])
    y = col('truth')
    group = col('group')
    labels = dict(raw_cosine=col('raw_cosine')==y,centered_cosine=col('centered_cosine')==y)
    for t in ARMS:
        p = col(t)
        nn = 'raw_cosine' if t.startswith('raw') else 'centered_cosine'
        labels[t+'_valid'] = col(t+'_first')>=0
        labels[t+'_complete'] = p>=0
        labels[t+'_correct'] = p==y
        labels[t+'_agrees'] = p==col(nn)
        labels[t+'_mass'] = col(t+'_mass')
        labels[t+'_forced'] = col(t+'_forced')==y
        labels[t+'_minus_cosine'] = (p==y).astype(int) - labels[nn].astype(int)
    for a,b in [('center_words','center'),('raw_words','raw'),('projected','center_words')]:
        for metric in ['correct','agrees']:
            labels[a+'_minus_'+b+'_'+metric] = labels[a+'_'+metric].astype(int)-labels[b+'_'+metric].astype(int)
    table = np.column_stack(list(labels.values())).astype(float)
    assert np.isfinite(table).all()
    bounds = np.quantile(boot_means(table,group,seed=77219),[.025,.975],axis=0)
    stats = {}
    for j,k in enumerate(labels):
        x = table[:,j]
        balanced = np.mean([x[y==i].mean() for i in np.unique(y)])
        stats[k] = dict(mean=float(x.mean()),ci95=bounds[:,j].tolist(),balanced=float(balanced))
        if not k.endswith('_mass'):
            stats[k].update(total=int(x.sum()),plus=int((x>0).sum()),minus=int((x<0).sum()))
    bins = []
    for ix in np.array_split(np.argsort(col('retained'),kind='stable'),4):
        measures = {k:float(v[ix].mean()) for k,v in labels.items() if k in
                 ['center_agrees','center_words_agrees','projected_agrees','center_words_correct',
                  'projected_correct','centered_cosine']}
        norms = col('retained')[ix]
        bins.append(dict(n=len(ix),low=float(norms.min()),high=float(norms.max()),means=measures))
    return dict(n=len(y),groups=len(np.unique(group)),metrics=stats,by_norm=bins)


def main():
    files = [F/'answers.sha256',ROOT/'question/scores.sha256',ROOT/'compass/scores.sha256']
    for p in files:
        check(p)
    rows = list(joined())
    assert len(rows)==N
    results = {}
    for name in ('pooled','song','hubert'):
        bank = [r for r in rows if r['series']==name]
        main = [r for r in bank if r['domain']!='zebra']
        parts = dict(main=main,distinct=[r for r in main if not r['duplicate']])
        if name!='hubert':
            for task in ['crow','otter','unseen','zebra']:
                parts[task] = [r for r in bank if r['domain']==task]
        results[name] = {k:summarize(v) for k,v in parts.items()}
        summary = results[name]['main']['metrics']
        print(name,len(main),{k:v['total'] for k,v in summary.items()
              if 'minus' not in k and k.endswith(('_complete','_correct','_agrees','_cosine'))})
    csvout(F/'paired.csv',rows)
    save(F/'scores.json',results)
    freeze(F/'scores.sha256',[F/'paired.csv',F/'scores.json',*files])


if __name__=='__main__':
    main()
