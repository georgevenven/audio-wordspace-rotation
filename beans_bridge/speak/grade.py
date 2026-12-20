"""Grade shifted and unshifted labels in sound order, counting every invalid as an error."""
from collections import Counter
import csv

import numpy as np
from common import ROOT, jread, check, save, freeze
from experiment import existing
from prompt import HERE, ALPHABET
from metrics import csvout, boot_means


def binding_report(episodes, chosen):
    data = []
    records = []
    pieces = {}
    for e in episodes:
        n, truth = e['nearest'], e['truth']
        v = {}
        flat = {k:e[k] for k in ('domain','id','truth','nearest','group','duplicate')}
        for tag, entry in e['arms'].items():
            x = entry['prediction']
            legal = x >= 0
            assert x in range(-1,4)
            assert legal == (entry['top'] in entry['choices'])
            assert entry['forced'] == np.argmax(entry['logits'])
            if legal:
                assert x == entry['forced'] and entry['piece'].strip() == entry['order'][x]
            pieces.setdefault(tag,Counter()).update([entry['piece']])
            v[tag+'_valid'] = int(legal)
            v[tag+'_correct'] = int(x == truth)
            v[tag+'_nearest'] = int(x == n)
            v[tag+'_forced'] = int(entry['forced'] == truth)
            v[tag+'_mass'] = entry['mass']
            v[tag+'_continues_E'] = int(entry['piece'].strip() == 'E')
            if tag in ('pattern', 'user'):
                assert not legal or 'stopped' in entry
                v[tag+'_finished'] = int(legal and entry['stopped'])
                v[tag+'_finished_correct'] = int(x == truth and entry['stopped'])
            flat[tag] = x
            flat[tag+'_forced'] = entry['forced']
            flat[tag+'_order'] = entry['order']
        a, b = (e['arms'][k] for k in (chosen, 'remap'))
        assert a['slot_sha'] == b['slot_sha']
        assert all((ALPHABET.index(l) + 1) % 4 == ALPHABET.index(r)
                   for l, r in zip(a['order'], b['order'], strict=True))
        x, y = a['prediction'], b['prediction']
        ok = min(x, y) >= 0
        v.update(both_legal=int(ok), stable_match=int(ok and x==y),
                 both_right=int(x==y==truth), follows_cosine=int(x==y==n),
                 changes_letter=int(ok and a['order'][x]!=b['order'][y]))
        for tag in ('shuffled','specific','both','pattern','user','span','broken','translated','subspace','centered','remap'):
            for endpoint in ('correct', 'nearest', 'forced', 'valid'):
                v['primary_vs_'+tag+'_'+endpoint] = v[chosen+'_'+endpoint] - v[tag+'_'+endpoint]
        for tag in ('shuffled','specific','both',chosen):
            for metric in ('correct','valid','forced'):
                v[tag+'_minus_original_'+metric] = v[tag+'_'+metric] - v['original_'+metric]
        records.append(flat)
        data.append(v)
    cols = list(data[0])
    groups = [r['group'] for r in episodes]
    values = np.array([[r[k] for k in cols] for r in data], float)
    assert np.isfinite(values).all()
    report = dict(n=len(data), distinct=len(set(groups)), metrics={}, first={k:v.most_common(12) for k,v in pieces.items()})
    for p in range(0, len(cols), 48):
        x = values[:,p:p+48]
        bands = np.quantile(boot_means(x, groups, seed=371515), [.025,.975], axis=0)
        for j,name in enumerate(cols[p:p+48]):
            r = x[:,j]
            entry = dict(mean=float(r.mean()), ci95=bands[:,j].tolist())
            if not name.endswith('_mass'):
                entry.update(total=int(r.sum()), positive=int((r>0).sum()), negative=int((r<0).sum()))
            report['metrics'][name] = entry
    return report, records


def main():
    check(HERE / 'outputs.sha256')
    check(ROOT / 'free/scores.sha256')
    pick = jread(HERE / 'selection.json')
    chosen = 'user' if pick['user']==pick['primary'] else 'pattern'
    rows = existing(HERE / 'outputs.jsonl')
    free = existing(ROOT / 'free/out.jsonl')
    letters = jread(ROOT / 'proof/format.json')['answer_tokens']
    grouped = {}
    for key,r in rows.items():
        grouped.setdefault(key[:2],{})[key[2]] = r
    episodes = []
    with (ROOT / 'span/beans-scored.csv').open() as f:
        for r in csv.DictReader(f):
            key = r['domain'], r['id']
            arms = grouped.pop(key)
            assert len(arms)==11
            old = free[key+('rigid',)]
            arms['original'] = dict(**old, prediction=old['strict'], choices=letters, order=ALPHABET)
            episodes.append(dict(domain=key[0], id=key[1], group=r['group'], truth=int(r['truth']),
                                 nearest=int(r['nearest']), duplicate=int(r['duplicate']), arms=arms))
    assert not grouped and len(episodes)==640
    paper = [r for r in episodes if r['domain']!='zebra']
    splits = {g:[r for r in episodes if r['domain']==g] for g in ['crow','otter','unseen','zebra']}
    splits.update(paper=paper, no_exact=[r for r in paper if not r['duplicate']])
    assert len(paper)==600 and len(splits['no_exact'])==598
    out = dict(selection=pick, primary=chosen, groups={})
    allrows = []
    for name, group in splits.items():
        stats, records = binding_report(group, chosen)
        out['groups'][name] = stats
        if name not in ('paper','no_exact'):
            allrows.extend(records)
        print(name, len(group), chosen, {k:stats['metrics'][k]['total'] for k in
             ('original_correct', 'shuffled_correct', 'specific_correct', 'both_correct', 'pattern_correct',
              'user_correct', chosen+'_valid', chosen+'_finished_correct','span_correct','broken_correct','both_right')})
    p = out['groups']['paper']['metrics']
    assert p['original_correct']['total']==5 and p['original_forced']['total']==410
    save(HERE/'scores.json',out)
    csvout(HERE/'paired.csv',allrows)
    freeze(HERE/'scores.sha256',[HERE/'outputs.sha256',HERE/'scores.json',HERE/'paired.csv',
        ROOT/'metrics.py',ROOT/'span/beans-scores.sha256'])


if __name__=='__main__':
    main()
