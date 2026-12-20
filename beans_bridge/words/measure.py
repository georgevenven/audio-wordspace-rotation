"""Separate recovery of the orientation words from comparison of continuous directions."""
from collections import Counter
import csv
import math
import sys
import numpy as np
from layout import (F, ROOT, ARMS, FIRST, SECOND, WORDS, check, save, freeze, H, jread, existing, arrange,
                    input_cases, prepare, dataset, Challenge, three, unit)


def token(text):
    return text.strip().casefold()


def code(piece):
    term = token(piece)
    return FIRST.index(term) if term in FIRST else -1


def output(row):
    return row.get('word', row['extra'][-1][1] if row['extra'] else '') if row['outcome'] == 'continued' else ''


def pieces(records):
    terms = [token(output(row)) for row in records if row['outcome'] == 'continued']
    return dict(n=len(records), outcomes=dict(Counter(v['outcome'] for v in records)), continued=len(terms),
                original=sum(t in FIRST for t in terms), alternative=sum(t in SECOND for t in terms),
                frequent=Counter(terms).most_common(12))


def word_consensus(items):
    nearest = [r for r in items if r['lexical'] >= 0]
    disagree = [r for r in nearest if r['lexical'] != r['acoustic']]
    rates = dict(n=len(items), unique=len(nearest), disagree=len(disagree))
    for text in ('user', 'pattern'):
        rates[text] = {name: sum(r[text] == r[name] for r in disagree) for name in ('acoustic', 'lexical', 'gold')}
        rates[text]['invalid'] = sum(r[text] == -1 for r in disagree)
    return rates


def resolve(labels):
    assert len(labels) == 5
    if sorted(labels[:4]) == [0, 1, 2, 3] and labels[4] in labels[:4]:
        return labels[:4].index(labels[4])
    return -1


def natural(items, property_name):
    return word_consensus([dict(acoustic=d['acoustic'], lexical=d[property_name], user=d['user'], pattern=d['pattern'],
                                gold=d['gold']) for d in items])


def continuation(items):
    rows = [r for r in items if r['extra_word'] >= 0]
    rank = Counter(v['extra_position'] for v in rows)
    return dict(n=len(rows), frequencies=dict(rank),
                first_key=sum(v['extra_position'] == 0 for v in rows),
                next_key=sum(v['extra_position'] == (v['pattern'] + 1) % 4 for v in rows),
                previous_key=sum(v['extra_position'] == (v['pattern'] - 1) % 4 for v in rows),
                selected_key=sum(v['extra_position'] == v['pattern'] for v in rows),
                query_word=sum(v['extra_word'] == v['query_word'] for v in rows),
                words=dict(Counter(FIRST[v['extra_word']] for v in rows)))


def pair_summary(rows):
    n = len(rows)
    table = np.zeros((4, 4), int)
    change = np.zeros((5, 5), int)
    pairs = Counter()
    for r in rows:
        a, b = r['target']
        x, y = r['asked']
        assert a != b and a < b
        table[r['word'], [a, b]] += 1
        change[x if x >= 0 else 4, y if y >= 0 else 4] += 1
        pairs[(x == a) + (y == b)] += 1
    return dict(n=n, both=pairs[2], first_only=sum(r['asked'][0] == r['target'][0] and r['asked'][1] != r['target'][1] for r in rows),
                second_only=sum(r['asked'][0] != r['target'][0] and r['asked'][1] == r['target'][1] for r in rows),
                neither=pairs[0], correct_individual=pairs[1] + 2 * pairs[2],
                different=sum(r['asked'][0] != r['asked'][1] and min(r['asked']) >= 0 for r in rows),
                invalid=sum(sum(n < 0 for n in r['asked']) for r in rows),
                forced_both=sum(r['target'] == r['legal'] for r in rows),
                target_by_word=table.tolist(), transitions_with_invalid=change.tolist())


def single_summary(cases):
    def score(rows):
        answers = [r['top'] for r in rows]
        affinity = [r['centered'] for r in rows]
        return dict(n=len(rows), in_set=sum(v >= 0 for v in answers),
                    same_geometry=sum(a == b for a, b in zip(answers, affinity)),
                    median_top_probability=float(np.median([r['prob'] for r in rows])),
                    most_common=Counter(r['piece'] for r in rows).most_common(8))
    return {k: score([r for r in cases if r['part'] == k]) for k in ('support', 'query', 'constructed')}


def analyze(dry=False):
    check(F / 'geometry.sha256')
    if not dry:
        check(F / 'observed.sha256')
    observations = {} if dry else existing(F / 'observed.jsonl')
    records = existing(ROOT / 'speak/outputs.jsonl')
    endings = existing(ROOT / 'speak/endings.jsonl')
    design = jread(F / 'design.json')
    words = arrange.vocab()
    probe = Challenge(words)
    literal = {}
    if not dry:
        for i, name in enumerate(WORDS):
            r = observations.pop(('literal', name))
            assert r['slot_sha'] == H(words[i].tobytes())
            literal[name] = r['piece']
    natural_rows = []
    details = []
    pairs = []
    stream = {}
    with (ROOT / 'speak/paired.csv').open() as f:
        official = {r['id']: r for r in csv.DictReader(f)}
    for (key, order, frames, _), (g, uid, _, x) in zip(input_cases(), dataset(), strict=True):
        assert key == (g, uid)
        v = frames['rigid']
        values = design[uid]
        original = records[g, uid, 'pattern']
        r = official[uid]
        assert order == original['order'] and original['prediction'] == int(r['pattern'])
        assert original['vector_sha'] == endings[key]['digest']
        stream[key] = {'rigid': endings[key]}
        source = prepare(x, 'span')
        assigned = np.argsort(sorted(range(4), key=lambda j: bytes.fromhex(H(source[j].tobytes())))).tolist()
        acoust = int((unit(v[:4]) @ unit(v[-1])).argmax())
        assert acoust == int(r['nearest'])
        extra = code(output(endings[key]))
        item = dict(group=g, id=uid, acoustic=acoust, gold=int(r['truth']), user=int(r['user']),
                    pattern=int(r['pattern']), extra_word=extra, extra_position=assigned.index(extra) if extra >= 0 else -1)
        for keyname, w in zip(('dot', 'cosine', 'centered'), probe.criteria, strict=True):
            labels = np.argmax(unit(v) @ w.T, axis=1).tolist()
            item[keyname] = resolve(labels)
        item['query_word'] = labels[4]
        item['mapped_identity'] = int(labels[:4] == assigned)
        natural_rows.append(item)
        if dry:
            continue
        for a in ARMS:
            record = observations.pop((g, uid, a))
            assert record['slot_sha'] == values['hashes'][a] and record['order'] == order
            stream[key][a] = record
        def identify(mode, j, slot, expected):
            rec = observations.pop((g, uid, mode + '_' + str(j)))
            assert rec['slot_sha'] == H(slot.tobytes())
            result = code(rec['piece'])
            details.append(dict(id=uid, group=g, part='constructed' if mode == 'artificial' else
                                'query' if j == 4 else 'support', index=j, top=result, centered=expected,
                                piece=rec['piece'], prob=math.exp(rec['full_max'] - rec['lognorm'])))
            return result
        names = [identify('repeat', j, u, labels[j]) for j, u in enumerate(v)]
        item['isolated'] = resolve(names)
        geometry, new = probe.probe(v[:4])
        assert geometry == values['pair']
        if new is None:
            continue
        asked, heard, legal = [], [], []
        for j, q in enumerate(new):
            heard.append(identify('artificial', j, q, geometry['word']))
            query = observations.pop((g, uid, 'lookup_' + str(j)))
            assert query['style'] == 'knn' and query['order'] == order
            assert query['slot_sha'] == H(np.vstack([v[:4], q]).tobytes())
            asked.append(query['prediction'] if query.get('stopped') else -1)
            legal.append(query['forced'])
        pairs.append(dict(group=g, id=uid, word=geometry['word'], margin=geometry['margin'],
                          target=geometry['target'], asked=asked, legal=legal, heard=heard,
                          same_heard=heard[0] >= 0 and heard[0] == heard[1]))
    assert not observations
    summaries = {}
    for domain in ['paper', 'crow', 'otter', 'unseen', 'zebra']:
        def belongs(g):
            return (g != 'zebra') if domain == 'paper' else (g == domain)
        data = [q for q in natural_rows if belongs(q['group'])]
        stats = dict(n=len(data), continuation=continuation(data),
            assigned_identity=sum(r['mapped_identity'] for r in data),
            conflicts={m:natural(data, m) for m in ('centered', 'cosine', 'dot')},
            wording={a:pieces([v[a] for (g, k), v in stream.items() if belongs(g)]) for a in (['rigid'] if dry else ['rigid', *ARMS])})
        summaries[domain] = stats
        if dry:
            continue
        actual = [p for p in pairs if belongs(p['group'])]
        stats['isolated'] = single_summary([r for r in details if belongs(r['group'])])
        stats['conflicts']['isolated'] = natural(data, 'isolated')
        same = [p for p in actual if p['same_heard']]
        strong = [p for p in actual if p['margin'] >= .05]
        stats['pairs'] = dict(all=pair_summary(actual), margin=pair_summary(strong),
                              same_word=pair_summary(same),
                              same_expected=pair_summary([p for p in same if p['word'] == p['heard'][0]]),
                              margin_and_same_word=pair_summary([p for p in strong if p['same_heard']]))
    print('Continuation', summaries['paper']['continuation'])
    print('Natural', summaries['paper']['conflicts'])
    if dry:
        return
    for tag, row in summaries['paper']['pairs'].items():
        print(tag, row['both'], '/', row['n'], 'different', row['different'], 'incomplete', row['invalid'])
    store_paths = []
    for f, rows in [('natural.csv', natural_rows), ('repetition.csv', details), ('pairs.csv', pairs)]:
        with (F / f).open('w', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        store_paths.append(F / f)
    save(F / 'scores.json', dict(literal=literal, summary=summaries))
    freeze(F / 'scores.sha256', [F / 'observed.sha256', F / 'scores.json', ROOT / 'speak/paired.csv', *store_paths])


if __name__ == '__main__':
    analyze('original' in sys.argv)
