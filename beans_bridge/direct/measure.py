"""Pair all responses by the original trial key. Score the unmodified chat answer."""
import csv
import sys

import numpy as np

from common import ROOT, save, check, freeze, jread
from ask import F, SIZES, existing
from metrics import boot_means, csvout


def truth(study):
    labels = ROOT/('question/paired.csv' if study=='beans' else f'letters/{study}-paired.csv')
    with labels.open() as f:
        for r in csv.DictReader(f):
            if study=='beans':
                series = r['encoder']
                if series not in ('pooled','song'):
                    continue
                domain = r['domain']
            else:
                series = r['series']
                domain = study
            yield (series,r['id']),domain,r


def joined(study):
    records = existing(F/f'{study}.jsonl')
    inputs = jread(F/'inputs.json')[study]
    for key,domain,r in truth(study):
        row = records.pop(key)
        planned = inputs.pop('/'.join(key))
        assert domain==row['domain']==planned['domain']
        order = planned['order']
        first = r['rigid'] if study=='beans' else r['user_first']
        assert int(first)==row['views']['rigid']['prediction']
        answer = dict(series=key[0],id=key[1],domain=domain,order=order,n=len(order),group=r['group'],
                      truth=int(r['truth']),nearest=int(r['nearest']),duplicate=int(r.get('duplicate',0)),
                      gap=r.get('gap',''),cosine_error=planned['cosine_error'])
        assert set(row['views'])==set(planned['sha'])
        for tag,d in row['views'].items():
            assert d['order']==order and d['style']=='knn' and d['slot_sha']==planned['sha'][tag]
            p = d['prediction']
            assert d['forced']==np.argmax(d['logits']) and -1<=p<len(order)
            assert (p>=0)==(d['top'] in d['choices'])
            if p>=0:
                assert p==d['forced'] and d['piece']==order[p] and 'stopped' in d and 'next_token' in d
            full = p if d.get('stopped') else -1
            if study=='beans' and r.get(tag+'_complete','')!='':
                assert full==int(r[tag+'_complete'])
            answer.update({tag:full,tag+'_first':p,tag+'_forced':d['forced'],tag+'_mass':d['mass']})
        yield answer
    assert not records and not inputs


def summarize(rows):
    def col(name):
        return np.array([r[name] for r in rows])
    names = [name[:-6] for name in rows[0] if name.endswith('_first')]
    y,nn = col('truth'),col('nearest')
    values = dict(cosine=nn==y)
    for t in names:
        clean,p = col(t),col(t+'_first')
        values[t+'_valid'] = p>=0
        values[t+'_complete'] = clean>=0
        values[t+'_correct'] = clean==y
        values[t+'_agrees'] = clean==nn
        values[t+'_same'] = (clean==col('rigid')) & (clean>=0)
        values[t+'_first_correct'] = p==y
        values[t+'_forced_correct'] = col(t+'_forced')==y
        values[t+'_mass'] = col(t+'_mass')
        values['over_'+t] = values['rigid_correct'].astype(int)-values[t+'_correct'].astype(int)
        values['match_over_'+t] = values['rigid_agrees'].astype(int)-values[t+'_agrees'].astype(int)
    values['over_cosine'] = values['rigid_correct'].astype(int)-values['cosine'].astype(int)
    table = np.column_stack(list(values.values())).astype(float)
    assert np.isfinite(table).all()
    groups = col('group')
    _,ix = np.unique(groups,return_inverse=True)
    counts = np.bincount(ix)
    bounds = np.quantile(boot_means(table,groups,seed=36877),[.025,.975],axis=0)
    stats = {}
    for i,k in enumerate(values):
        x = table[:,i]
        macro = np.mean(np.bincount(ix,weights=x)/counts)
        stats[k] = dict(mean=float(x.mean()),equal_group=float(macro),ci95=bounds[:,i].tolist())
        if not k.endswith('_mass'):
            stats[k].update(total=int(x.sum()),plus=int((x>0).sum()),minus=int((x<0).sum()))
    return dict(n=len(rows),groups=len(counts),metrics=stats)


def score(study):
    deps = [F/f'{study}.sha256',ROOT/('question/scores.sha256' if study=='beans' else f'letters/{study}-scores.sha256')]
    for p in deps:
        check(p)
    rows = list(joined(study))
    assert len(rows)==SIZES[study]
    out = {}
    for name in sorted({r['series'] for r in rows}):
        block = [r for r in rows if r['series']==name]
        if study=='beans':
            paper = [r for r in block if r['domain']!='zebra']
            parts = dict(all_tasks=paper,distinct=[r for r in paper if not r['duplicate']])
            for domain in ('crow','otter','unseen','zebra'):
                parts[domain] = [r for r in block if r['domain']==domain]
        else:
            parts = dict(all_tasks=block)
        out[name] = {k:summarize(v) for k,v in parts.items()}
        scores = out[name]['all_tasks']['metrics']
        print(study,name,len(parts['all_tasks']),{k:v['total'] for k,v in scores.items()
              if k=='cosine' or (k.endswith(('_complete','_correct','_agrees')) and
              not k.endswith(('_first_correct','_forced_correct')))})
    files = F/f'{study}-scores.json',F/f'{study}-paired.csv'
    save(files[0],out)
    # The two original banks have different controls. Keep the union of columns.
    header = dict.fromkeys(k for r in rows for k in r)
    csvout(files[1],[dict(header,**r) for r in rows])
    freeze(F/f'{study}-scores.sha256',[*files,*deps])


if __name__=='__main__':
    score(sys.argv[1])
