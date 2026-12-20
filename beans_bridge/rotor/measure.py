"""Compare the donor's letter signal at fixed receiver coordinates."""
import csv
import numpy as np
from common import ROOT, check, freeze, save
from metrics import csvout, boot_means
from run_study import CONTROLS, FRAMES, HERE, read_existing


def contrast(ordinary, shifted, n):
    m = (n + 1) % 4
    return float(shifted[m] - shifted[n] - ordinary[m] + ordinary[n])


def extract(item, previous, n, truth):
    scores = item['scores']
    logits = {k: np.array(v['logits']) for k, v in scores.items()}
    s = {}
    for name, values in logits.items():
        if name.endswith('_shift') or name == 'self':
            continue
        s[name + '_nearest'] = int(values.argmax() == n)
        s[name + '_truth'] = int(values.argmax() == truth)
        s[name + '_mass'] = scores[name]['prob']
        shifted = logits[name + '_shift']
        s[name + '_successor'] = int(shifted.argmax() == (n + 1) % 4)
        s[name + '_binding'] = contrast(values, shifted, n)
    for group in CONTROLS:
        prior = np.asarray(previous['scores'][group])
        initial = contrast(logits['random'], prior, n)
        tag = 'rigid_into_random_' + group
        s['random_into_random_' + group + '_binding'] = initial
        s['change_' + group] = s[tag + '_binding'] - initial
        for endpoint in ('nearest', 'truth', 'mass'):
            s['transfer_' + group + '_' + endpoint] = s[tag + '_' + endpoint] - s['random_' + endpoint]
    for group in ('matched', 'mass'):
        s['over_' + group] = s['change_selected'] - s['change_' + group]
    s['over_subspace'] = s['rigid_into_random_selected_binding'] - s['subspace_into_random_selected_binding']
    for endpoint in ('nearest', 'truth', 'mass', 'binding'):
        s['reverse_' + endpoint] = s['random_into_rigid_selected_' + endpoint] - s['rigid_' + endpoint]
        s['total_' + endpoint] = s['rigid_' + endpoint] - s['random_' + endpoint]
    return s


def summarize(items):
    keys = list(items[0]['summary'])
    g = [r['query'] for r in items]
    values = np.array([[r['summary'][k] for k in keys] for r in items], float)
    assert np.all(np.isfinite(values))
    b = boot_means(values, g, seed=543902)
    ci = np.quantile(b, [.025, .975], axis=0)
    return dict(n=len(g), queries=len(set(g)), metrics={
        name: dict(mean=float(mean), ci95=band.tolist())
        for name, mean, band in zip(keys, values.mean(0), ci.T, strict=True)})


def main():
    check(HERE / 'locked.sha256')
    check(ROOT / 'span/beans-scores.sha256')
    primary = read_existing(HERE / 'outputs.jsonl')
    original = read_existing(ROOT / 'heads/outputs.jsonl')
    entries = []
    with (ROOT / 'span/beans-scored.csv').open() as f:
        for r in csv.DictReader(f):
            key = r['domain'], r['id']
            n, truth = int(r['nearest']), int(r['truth'])
            values = extract(primary[key], original[key], n, truth)
            entries.append(dict(domain=key[0], id=key[1], query=r['group'], duplicate=int(r['duplicate']),
                                nearest=n, truth=truth, summary=values))
    assert len(primary) == len(entries) == 640
    checks = [row['checks'][a] for row in primary.values() for a in FRAMES]
    audit = dict(n=len(checks), max_error=max(c['max_logit'] for c in checks),
                 stable=sum(c['same_top'] for c in checks),
                 self_max=max(r['self_gap'] for r in primary.values()))
    print(audit)
    paper = [r for r in entries if r['domain'] != 'zebra']
    groups = dict(paper=paper, no_exact=[r for r in paper if not r['duplicate']])
    assert [len(g) for g in groups.values()] == [600, 598]
    groups.update({g: [r for r in entries if r['domain'] == g] for g in ('crow','otter','unseen','zebra')})
    result = dict(checks=audit, groups={})
    for name, items in groups.items():
        stats = summarize(items)
        result['groups'][name] = stats
        print(name, {k: round(stats['metrics'][k]['mean'], 4) for k in
              ['change_selected', 'over_matched', 'over_mass', 'over_subspace',
               'transfer_selected_nearest', 'reverse_nearest']}, flush=True)
    path = HERE / 'paired.csv'
    csvout(path, [{**{k: v for k, v in r.items() if k != 'summary'}, **r['summary']} for r in entries])
    save(HERE / 'scores.json', result)
    freeze(HERE / 'scores.sha256', [HERE / 'locked.sha256', ROOT / 'span/beans-scores.sha256',
                                   ROOT / 'metrics.py', HERE / 'scores.json', path])


if __name__ == '__main__':
    main()
