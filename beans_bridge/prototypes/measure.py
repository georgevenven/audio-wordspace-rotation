"""Predeclared agreement with raw cosine, separately scored against natural descriptions."""
import csv
from collections import Counter

import numpy as np

from common import ROOT, check, save, freeze, jread
from listening import existing, P, ARMS
from metrics import csvout, boot_means


def letter(s):
    return 'ABCD'.index(s)


def summarize(rows):
    stats = {}
    x = np.array([r['truth'] for r in rows])
    nn = np.array([r['song'] for r in rows])
    columns = {}
    for a in ARMS:
        y = np.array([r[a] for r in rows])
        z = np.array([r[a+'_forced'] for r in rows])
        columns[a+'_valid'] = (y >= 0)
        columns[a+'_correct'] = y==x
        columns[a+'_nearest'] = y==nn
        columns[a+'_forced_correct'] = z==x
        columns[a+'_forced_nearest'] = z==nn
        if a=='mel':
            columns[a+'_own_nearest'] = y==np.array([r['direct_mel'] for r in rows])
        if a=='centered':
            columns[a+'_own_nearest'] = y==np.array([r['direct_centered'] for r in rows])
    columns['both_right'] = columns['rigid_correct'] & columns['remap_correct']
    columns['same_choice'] = np.array([r['rigid']==r['remap'] and r['rigid']>=0 for r in rows])
    for a in ('song','direct_mel','direct_centered','initial'):
        columns[a+'_correct'] = np.array([r[a] for r in rows]) == x
    for a in ('song','initial','remap','broken','random','mel','centered'):
        columns['over_'+a] = columns['rigid_correct'].astype(int) - columns[a+'_correct'].astype(int)
    columns['over_random_match'] = columns['rigid_nearest'].astype(int) - columns['random_nearest'].astype(int)
    values = np.column_stack(list(columns.values())).astype(int)
    groups = [r['query'] for r in rows]
    b = boot_means(values,groups,seed=408122)
    bands = np.quantile(b,[.025,.975],axis=0)
    for j,k in enumerate(columns):
        v = values[:,j]
        stats[k] = dict(numerator=int(v.sum()),mean=float(v.mean()),ci95=bands[:,j].tolist(),
                        positive=int(np.sum(v>0)),negative=int(np.sum(v<0)))
    return dict(n=len(rows),groups=len(set(groups)),metrics=stats)


def main():
    check(P/'locked.sha256')
    check(ROOT/'sketch/scores.sha256')
    src = existing(P/'outputs.jsonl')
    audit = {tuple(r['key']):r for r in jread(P/'checks.json')}
    table = []
    with (ROOT/'sketch/scored.csv').open() as f:
        for row in csv.DictReader(f):
            task, key = row['task'], row['id']
            prior = audit.pop((task,key))
            x = dict(task=task,id=key,query=row['query'],truth=letter(row['gold']),song=letter(row['song']),
                     direct_mel=letter(row['mel']),direct_centered=letter(row['song_centered']),initial=letter(row['glimmer']))
            if 'exclusion' not in prior:
                assert x['song']==prior['rigid']['before']==prior['rigid']['after']
                assert x['direct_mel']==prior['mel']['before']
                assert x['direct_centered']==prior['centered']['before']
            for name in ARMS:
                r = src.pop((task,key,name))
                if name=='remap':
                    assert r['order']==prior['changed']
                else:
                    assert r['order']==prior['order']
                x[name] = r['prediction']
                x[name+'_forced'] = r['forced']
            table.append(x)
    assert not src and not audit and len(table)==529
    groups={name:summarize([r for r in table if r['task']==name]) for name in ('crow','other','zebra')}
    assert groups['crow']['metrics']['song_correct']['numerator']==92
    for name,d in groups.items():
        print(name,d['n'],{k:d['metrics'][k]['numerator'] for k in
              ('rigid_nearest','rigid_correct','rigid_valid','song_correct','mel_correct','broken_correct','random_correct')})
    save(P/'scores.json',groups)
    csvout(P/'paired.csv',table)
    freeze(P/'scores.sha256',[P/'locked.sha256',P/'scores.json',P/'paired.csv',ROOT/'metrics.py'])


if __name__=='__main__':
    main()
