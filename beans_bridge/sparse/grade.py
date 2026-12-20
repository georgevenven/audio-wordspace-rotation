"""Score channel recovery and presence only after all mapping decisions are locked."""
import csv
from collections import defaultdict
from build import HERE, ROOT, LABELS, TOTAL, CAT, SEEDS, PRIOR, OTHER
from common import check, freeze, hashfile, jread, save
import numpy as np

CLASSES = ['Aves', 'Amphibia', 'Mammalia', 'Insecta']


def prepare():
    check(HERE / 'predictions.sha256')
    check(HERE / 'plan.sha256')
    reg = ROOT.parent / 'beans_gap/perch/groups.csv'
    assert hashfile(reg) == 'f7e5909095c338a4975457f2052bd7080328d7ee379aeedbf328059a4c6bf6ea'
    with reg.open() as f:
        source = list(csv.DictReader(f))
    assert [r['name'] for r in source] == jread(CAT / 'names.json')
    truth = np.array([CLASSES.index(r['group']) if r['group'] in CLASSES else OTHER for r in source])
    with (CAT / 'taxonomy-scored.csv').open() as f:
        observations = list(csv.DictReader(f))
    assert len(observations) == 4940
    return truth, observations


def ratio(exact, task, take):
    score = []
    for k in range(4):
        active = take & (task == k)
        if not active.any():
            return None
        score.append(float(exact[active].mean()))
    return float(np.mean(score))


def paired(success, task, source):
    # Equal task weight. Repeated tasks on one recording travel together in a draw.
    delta = np.column_stack(list(success.values()))
    blocks = np.zeros((source.max() + 1, 4, delta.shape[1] + 1))
    np.add.at(blocks, (source, task), np.column_stack((np.ones(len(source)), delta)))
    rng = np.random.default_rng(92796)
    n = len(blocks)
    paths = []
    for i in range(0, 9999, 96):
        ids = rng.integers(n, size=(min(96, 9999 - i), n))
        counts = np.array([np.bincount(s, minlength=n) for s in ids])
        z = (counts @ blocks.reshape(n, -1)).reshape(len(ids), 4, -1)
        paths.append((z[:, :, 1:] / z[:, :, :1]).mean(1))
    draws = np.concatenate(paths)
    point = np.stack([delta[task == i].mean(0) for i in range(4)]).mean(0)
    def interval(x):
        return np.quantile(x, [.025, .975]).tolist()
    return {m: dict(score=float(point[i]), interval=interval(draws[:, i]),
                    primary_minus=float(point[0] - point[i]),
                    diff_interval=interval(draws[:, 0] - draws[:, i]))
            for i, m in enumerate(success)}


def grade():
    truth, cases = prepare()
    design = jread(HERE / 'design.json')
    with np.load(HERE / 'predictions.npz', allow_pickle=False) as bank:
        taxonomy, votes, uniform = bank['assignments'], bank['yes'], bank['flat']
    index = {s: i for i, s in enumerate(design['stems'])}
    source = np.array([index[q['audio']] for q in cases])
    task = np.array([LABELS.index(q['task']) for q in cases])
    gold = np.array([int(q['gold']) for q in cases])
    assert len(set(source)) == 3733 and len(set(q['id'] for q in cases)) == len(cases)
    top = np.array(design['max_channel'])[source]
    headers = design['specs']
    all_cases = np.ones_like(task, bool)
    control = {k: np.array([int(r[k]) for r in cases]) == gold for k in ('registry', 'hard')}
    tests = defaultdict(list)
    rows = []
    gathered = defaultdict(list)
    for i, spec in enumerate(headers):
        budget, seed, method = spec['n'], spec['seed'], spec['method']
        order = np.random.default_rng(seed).permutation(TOTAL)
        hidden = np.ones(TOTAL, bool)
        hidden[order[:budget]] = False
        labels = taxonomy[i]
        match = labels == truth
        selection = hidden[top] & (top >= 0)
        fields = dict(all_macro_recall=ratio(match, truth, np.ones(TOTAL, bool)),
                      hidden_channels=int(hidden.sum()),
                      hidden_accuracy=float(match[hidden].mean()) if hidden.any() else None,
                      hidden_macro_recall=ratio(match, truth, hidden), hidden_audio_n=int(selection.sum()))
        for confidence, array in [('standard', votes), ('uniform', uniform)]:
            if confidence == 'uniform' and method != 'vote':
                continue
            success = array[source, i, task] == gold
            if budget == TOTAL and method == 'direct':
                np.testing.assert_array_equal(success, control['hard'])
            key = method if confidence == 'standard' else 'uniform'
            result = dict(n=budget, seed=seed, method=key,
                          macro=ratio(success, task, all_cases), hidden_audio=ratio(success, task, selection),
                          **{c: float(success[task == j].mean()) for j, c in enumerate(CLASSES)}, **fields)
            rows.append(result)
            gathered[(budget, key)].append(result)
            if budget == 1024:
                tests[key].append(success)
    average = {m: np.mean(tests[m], axis=0) for m in ('vote', 'direct', 'single', 'omit_self', 'shuffled', 'centroid', 'uniform')}
    assert all(len(v) == len(SEEDS) for v in tests.values())
    compare = paired(dict(**average, **control), task, source)
    print('1,024 label draws versus controls', compare)
    table = []
    for (n, method), subset in sorted(gathered.items()):
        assert len(subset) == (1 if n == TOTAL else len(SEEDS))
        out = dict(n=n, method=method, draws=len(subset))
        scores = [r['macro'] for r in subset]
        out.update(min=min(scores), max=max(scores))
        for k in ['macro', 'hidden_audio', 'hidden_accuracy', 'all_macro_recall', 'hidden_macro_recall', *CLASSES]:
            values = [r[k] for r in subset]
            assert all(v is None for v in values) or all(v is not None for v in values)
            out[k] = float(np.mean(values)) if values[0] is not None else None
        table.append(out)
        if method in ('vote', 'shuffled', 'closed', 'genus'):
            print(n, method, {k: round(v, 4) if v is not None else None for k, v in out.items() if k not in ['n', 'method', 'draws']})
    assert abs(compare['vote']['score'] - next(r['macro'] for r in table if r['method']=='vote' and r['n']==1024)) < 1.e-12
    for name, table_data in [('draws', rows), ('rates', table)]:
        with (HERE / (name + '.csv')).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(table_data[0]))
            writer.writeheader()
            writer.writerows(table_data)
    save(HERE / 'results.json', dict(primary=compare, summaries=table))
    freeze(HERE / 'grades.sha256', [HERE / 'predictions.sha256', HERE / 'results.json',
                                     HERE / 'draws.csv', HERE / 'rates.csv', CAT / 'taxonomy-scored.csv'])


if __name__ == '__main__':
    grade()
