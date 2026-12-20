"""Report classifier-channel recovery separately from end-task accuracy."""
from collections import defaultdict
import csv
import numpy as np

from common import check, freeze, jread, save, LABELS
from grade import prepare, paired, CLASSES
from walk import HERE, SEEDS, TOTAL


def used(indices, seed, budget):
    mask = np.zeros(TOTAL, bool)
    if seed == 'full':
        mask[:] = True
    else:
        mask[indices[seed][:budget]] = True
    return mask


def analyze():
    check(HERE / 'walk-votes.sha256')
    check(HERE / 'walk-dictionary.sha256')
    check(HERE / 'graph.sha256')
    check(HERE / 'walk-plan.sha256')
    truth, questions = prepare()
    info = jread(HERE / 'walk_design.json')
    stems = jread(HERE / 'design.json')['stems']
    index = {k: i for i, k in enumerate(stems)}
    audio = np.array([index[q['audio']] for q in questions])
    task = np.array([LABELS.index(q['task']) for q in questions])
    gold = np.array([int(q['gold']) for q in questions])
    compare = {m: np.array([int(q[m]) for q in questions]) == gold for m in ('soft', 'hard', 'registry')}
    with np.load(HERE / 'walk_votes.npz', allow_pickle=False) as f:
        votes = f['yes']
    with np.load(HERE / 'walk_dictionary.npz', allow_pickle=False) as f:
        assignment = f['assignment']
    with np.load(HERE / 'walk_graph.npz', allow_pickle=False) as f:
        indices = {str(k): f[str(k)] for k in list(SEEDS) + ['coverage']}
    assert votes.shape[1] == len(assignment) == len(info['columns'])
    by_label = defaultdict(list)
    cluster = defaultdict(list)
    all_rows = []
    for i, spec in enumerate(info['columns']):
        method, budget, seed = spec['method'], spec['n'], spec['dictionary']
        correct = votes[audio, i, task] == gold
        hidden = ~used(indices, seed, budget)
        same = truth == assignment[i]
        if seed == 'full':
            if method == 'direct':
                np.testing.assert_array_equal(correct, compare['hard'])
            compare[method] = correct
        if budget == 1024 and seed.isdigit():
            by_label[method].append(correct)
        names = dict(spec)
        for j, key in enumerate(CLASSES):
            names[key] = float(correct[task == j].mean())
            ix = hidden & (truth == j)
            names['hidden_' + key] = float(same[ix].mean()) if ix.any() else None
        names['score'] = float(np.mean([names[k] for k in CLASSES]))
        names['macro_hidden'] = float(np.mean([names['hidden_' + k] for k in CLASSES])) if hidden.any() else None
        all_rows.append(names)
        cluster[('random' if seed.isdigit() else seed, budget, method)].append(names)
    aggregates = []
    for (procedure, budget, method), rr in sorted(cluster.items()):
        summary = dict(method=method, n=budget, acquisition=procedure, draws=len(rr))
        assert len(rr) == (len(SEEDS) if procedure == 'random' else 1)
        for key in [*CLASSES, *['hidden_' + k for k in CLASSES], 'score', 'macro_hidden']:
            if rr[0][key] is not None:
                summary[key] = float(np.mean([r[key] for r in rr]))
            else:
                summary[key] = None
        summary['range'] = [min(r['score'] for r in rr), max(r['score'] for r in rr)]
        aggregates.append(summary)
        if method == 'walk':
            print(procedure, budget, summary)
    pooled = {k: np.mean(values, axis=0) for k, values in by_label.items()}
    assert list(pooled)[0] == 'walk'
    checks = paired(dict(**pooled, **compare), task, audio)
    genus = paired(dict(genus=compare['genus'], closed=compare['closed'], hard=compare['hard'],
                        registry=compare['registry'], soft=compare['soft']), task, audio)
    print('Primary comparisons', checks)
    print('Full genus comparison', genus)
    with (HERE / 'walk_rates.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    save(HERE / 'walk_results.json', dict(summaries=aggregates, primary=checks, genus=genus))
    freeze(HERE / 'walk-results.sha256', [HERE / 'walk_results.json', HERE / 'walk_rates.csv',
                                           HERE / 'walk-votes.sha256', HERE / 'grades.sha256'])


if __name__ == '__main__':
    analyze()
