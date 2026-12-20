"""Paired recording analysis after all responses and artificial pilot choices are frozen."""
from collections import Counter, defaultdict
import csv
import sys

from ask import load
from layout import (HOME, ROOT, H, LABELS, PRIOR, EPISODE, TRUTH_TABLE, LETTERS, REPLIES, check, freeze, jread, save,
                    schedule, question_bank, shifted, pair, render, intro, make_signal, configurations, pilots)
import numpy as np
sys.path.insert(0, str(ROOT / 'sparse'))
from grade import paired


def validate():
    check(HOME / 'responses.sha256')
    check(HOME / 'choice.sha256')
    check(HOME / 'inputs.sha256')
    check(HOME / 'plan.sha256')
    pilot = load(HOME / 'artificial.jsonl')
    selected = jread(HOME / 'choice.json')
    responses = load(HOME / 'responses.jsonl')
    vectors = np.load(HOME / 'tags.npy', allow_pickle=False)
    for cfg in configurations():
        correct = []
        for tag, mass, truth in pilots():
            signature = H(make_signal(mass, cfg, vectors).tobytes())
            for j in range(4):
                v = pilot.pop((cfg, tag, j))
                assert v['slots'] == signature
                correct.append(int(v['first'] == truth[j]))
        assert len(correct) == 128 and np.mean(correct) == selected['scores'][cfg][0]
    assert not pilot
    for name, prefix in [('four', '4'), ('one', '1')]:
        pick = min((k for k in configurations() if k.startswith(prefix)),
                   key=lambda k: (-selected['scores'][k][0], -selected['scores'][k][1], k))
        assert selected[name] == pick
    count = 0
    keys = set()
    for k, cfg, question, symbols, x, complete in schedule(selected, vectors):
        r = responses[k]
        assert k not in keys
        keys.add(k)
        assert r['config'] == cfg and r['prompt'] == H(render(intro(cfg) + question))
        assert r['slots'] == H(x.tobytes())
        assert r['legal'] == np.argmax(r['logits'])
        assert r['first'] == (r['choices'].index(r['top']) if r['top'] in r['choices'] else -1)
        assert r['first'] < 0 or symbols[r['first']] == r['piece']
        assert ('stopped' in r) == (complete and r['first'] >= 0)
        assert abs(np.exp(np.array(r['logits']) - r['lognorm']).sum() - r['mass']) < 1.e-9
        count += 1
    assert len(responses) == count == 17114
    return responses


def scoring(responses, cases):
    _, groups = question_bank()
    records = {r['id']: r for r in cases}
    probabilities = jread(HOME / 'probabilities.json')
    index = {k: i for i, k in enumerate(sorted(probabilities))}
    rows, routing = [], []
    omissions, pairs = [], []
    for stem, tasks in groups.items():
        p = np.array(probabilities[stem])
        hard = (p > PRIOR).astype(int)
        common, base = {}, {}
        for a, items in tasks.items():
            for uid in items:
                ref = records[uid]
                assert ref['task'] == LABELS[a] and ref['audio'] == stem
                row = dict(uid=uid, group=a, source=index[stem], gold=int(ref['gold']), arithmetic=int(hard[a]),
                           registry=int(ref['registry']), original=int(ref['soft']))
                for condition in EPISODE:
                    r = responses[uid, condition]
                    assert common.setdefault(condition, r['slots']) == r['slots']
                    variant = (r['inputs'], r['first'], r['legal'])
                    assert base.setdefault((a, condition), variant) == variant
                    row[condition] = r['first']
                    row[condition + '_legal'] = r['legal']
                first = responses[uid, 'four']
                row['complete'] = row['four'] if first.get('stopped') else -1
                rows.append(row)
        if len(tasks) < 2:
            continue
        selection, binding = pair(stem, tasks)
        pair_gold = [{int(records[item]['gold']) for item in tasks[j]} for j in selection]
        if any(len(t) != 1 for t in pair_gold):
            omissions.append(stem)
            continue
        truth = tuple(next(iter(values)) for values in pair_gold)
        gold = TRUTH_TABLE.index(truth)
        direct = TRUTH_TABLE.index(tuple(hard[t] for t in selection))
        independent = tuple(base[t, 'four'][1] for t in selection)
        route = TRUTH_TABLE.index(independent) if min(independent) >= 0 else -1
        answer = dict(source=index[stem], a=selection[0], b=selection[1], gold=gold,
                      arithmetic=direct, separate=route)
        pair_inputs = []
        for method, code in [('route', binding), ('shift', shifted(binding))]:
            r = responses[stem, method]
            assert r['slots'] == common['four']
            pair_inputs.append(r['inputs'])
            for form in ('first', 'legal'):
                k = r[form]
                answer[method + '_' + form] = code.index(LETTERS[k]) if k >= 0 else -1
        assert pair_inputs[0] != pair_inputs[1]
        routing.append(answer)
    assert len(rows) == 4940 and len(routing) + len(omissions) == 1147
    truth = np.array([i['gold'] for i in rows])
    task = np.array([i['group'] for i in rows])
    source = np.array([i['source'] for i in rows])
    methods = ['complete', 'four', 'four_legal', 'moved', 'moved_legal', 'one', 'one_legal',
               'arithmetic', 'registry', 'original']
    valid = {}
    correct = {}
    for name in methods:
        values = np.array([i[name] for i in rows])
        valid[name] = int(np.sum(values >= 0))
        correct[name] = values == truth
    evidence = paired(correct, task, source)
    for method, metrics in evidence.items():
        metrics['valid'] = valid[method]
        metrics['right'] = int(sum(correct[method]))
        metrics['groups'] = [float(correct[method][task == i].mean()) for i in range(4)]
        print(method, 'valid', valid[method], 'score', round(metrics['score'], 5), metrics['groups'])
    expected = jread(ROOT / 'sparse/walk_results.json')['genus']['genus']['score']
    assert abs(evidence['arithmetic']['score'] - expected) < 1.e-10
    extra = routing_scores(routing)
    extra['excluded'] = omissions
    print('Reassignment', extra)
    return rows, routing, dict(individual=evidence, paired=extra)


def routing_scores(pairs):
    y = np.array([q['gold'] for q in pairs])
    order = np.bincount(y, minlength=4).tolist()
    scores = {}
    for method in ('arithmetic', 'separate', 'route_first', 'shift_first', 'route_legal', 'shift_legal'):
        x = np.array([q[method] for q in pairs])
        rates = [float((x[y == j] == j).mean()) if count else None for j, count in enumerate(order)]
        scores[method] = dict(valid=int(np.sum(x >= 0)), right=int(np.sum(y == x)), score=float(np.mean(y == x)),
                              rates=rates, balanced=float(np.mean([v for v in rates if v is not None])))
    for suffix in ('first', 'legal'):
        a = np.array([v['route_' + suffix] for v in pairs])
        b = np.array([v['shift_' + suffix] for v in pairs])
        scores[suffix + '_joint'] = dict(both=int(np.sum((a == y) & (b == y))),
            follows_change=int(np.sum((a == b) & (a >= 0))), unchanged_symbol=int(np.sum((a >= 0) & (b >= 0) & (a == (b + 1) % 4))))
    return dict(n=len(pairs), counts=order, outcomes=scores)


def grade():
    responses = validate()
    with (ROOT / 'catalog/taxonomy-scored.csv').open() as stream:
        cases = list(csv.DictReader(stream))
    decisions, changes, report = scoring(responses, cases)
    for key, data in [('individual', decisions), ('changes', changes)]:
        with (HOME / (key + '.csv')).open('w', newline='') as fp:
            table = csv.DictWriter(fp, fieldnames=list(data[0]))
            table.writeheader()
            table.writerows(data)
    save(HOME / 'scores.json', report)
    freeze(HOME / 'scores.sha256', [HOME / x for x in ('responses.sha256', 'individual.csv', 'changes.csv',
            'scores.json')] + [ROOT / 'catalog/taxonomy-scored.csv', ROOT / 'sparse/walk_results.json'])


if __name__ == '__main__':
    grade()
