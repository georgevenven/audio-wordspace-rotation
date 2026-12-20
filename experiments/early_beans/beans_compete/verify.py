"""Verify the archived prompts and independently score the first replies in pure Python."""
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import date
import csv
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
ANIMALS = ('Amphibia', 'Insecta', 'Mammalia')
WORDS = dict(zip(ANIMALS, ('amphibian', 'insect', 'mammal')))
ORDER = 'BJELMNX'


def read(name):
    return (ROOT / name).read_text(encoding='utf-8')


def load(name):
    return json.loads(read(name + '.json'))


def rows(name):
    return list(csv.DictReader(read(name + '.csv').splitlines()))


def close(a, b):
    assert isclose(a, b, rel_tol=1e-10, abs_tol=1e-10), (a, b)


def hashes():
    for group in ('selection', 'locked', 'replies', 'blind', 'results', 'energy_plan', 'energy_data', 'package'):
        for line in read(group + '.sha256').splitlines():
            digest, path = line.split('  ', 1)
            assert sha256((ROOT / path).read_bytes()).hexdigest() == digest, path


def verify_evidence(data):
    ref = load('reference')
    assert len({r['digest'] for r in data}) == 270
    for enc in ['perch', 'mel', 'song']:
        assert len(ref[enc]) == 128 and all(len(v) == 7 for v in ref[enc])
        columns = [sorted(c) for c in zip(*ref[enc])]
        for row in data:
            x = row[enc + '_delta']
            assert len(x) == 7 and all(isfinite(a) and 0 <= a <= 2 for a in x)
            ranks = [bisect_right(c, a) for c, a in zip(columns, x)]
            assert row[enc] == ''.join(str(min(9, n * 10 // 128)) for n in ranks)
    assert all(len(r['direct']) == 8 for r in data)


def decode(data):
    spec, audits = load('batches'), load('audit')
    assert len(spec) == 8 and set(spec) == set(audits)
    out = [{'path': d['path']} for d in data]
    for tag, info in spec.items():
        a = audits[tag]
        assert (a['model'], a['reasoning'], a['tier']) == ('gpt-6.3-astra', 'low', 'default')
        assert a['status'] == 'completed' and a['runs'] == a['commands'] == 1
        assert a['other_tools'] == 0 and a['groups'] == 27 and a['intact']
        assert a['request_matches'] and a['reply_matches']
        assert a['command'].endswith('/inputs/' + tag + ".txt'")
        prompt = read('inputs/' + tag + '.txt')
        assert len(prompt) == a['chars'] == info['characters']
        header, *blocks = prompt.split('\nGroup ')
        answers = read('responses/' + tag + '.txt').splitlines()
        assert len(blocks) == len(answers) == 27
        enc, method = info['encoder'], info['method']
        codes = info['codes']
        assert set(codes) == set(ANIMALS)
        assert header.splitlines()[1:4] == [f'{i} {WORDS[c]}' for i, c in enumerate(codes, 1)]
        idx = list(range(270))
        if method == 'perch_repeat':
            idx.sort(key=lambda i: sha256(('reorder-v1/' + data[i]['path']).encode()).digest())
            assert codes == ['Mammalia', 'Amphibia', 'Insecta']
        else:
            assert tuple(codes) == ANIMALS
        assert idx == info['order']
        for group, (block, reply) in enumerate(zip(blocks, answers), 1):
            gid, *lines = block.strip().splitlines()
            rid, *words = reply.split()
            assert gid == rid == f'{group:02d}' and len(lines) == len(words) == 10
            for j, (line, word) in enumerate(zip(lines, words)):
                pos = idx[(group - 1) * 10 + j]
                r = data[pos]
                if enc == 'direct':
                    expected = list(map(str, r['direct']))
                else:
                    expected = [k + r[enc][ORDER.index(k)] for k in info['columns']]
                assert line.split() == [str(j + 1)] + expected
                assert sorted(word) == list('123')
                assert method not in out[pos]
                out[pos][method] = ''.join(str(1 + ANIMALS.index(codes[int(c)-1])) for c in word)
    assert out == rows('blind')
    return out


def class_probs(row, sound):
    preds = {}
    for name, rank in row.items():
        if name != 'path':
            preds[name] = [int(rank[0] == c) for c in '123']
    f = sound['direct'][1]
    preds['freq_rule'] = [int(1000 <= f < 4000), int(f >= 4000), int(f < 1000)]
    peaks = [sound['perch'][i] for i in (4, 6, 3)]
    preds['band_rule'] = [int(x == max(peaks)) / peaks.count(max(peaks)) for x in peaks]
    preds['chance'] = [1/3] * 3
    return preds


def compare(summary, panel, idx, probs, actual, method):
    assert summary['n'] == len(idx)
    classes = [[i for i in idx if actual[i] == c] for c in range(3)]
    matrix = [[sum(probs[i][j] for i in part) for j in range(3)] for part in classes]
    for c, part in enumerate(classes):
        for j in range(3):
            close(matrix[c][j], summary['confusion'][c][j])
        close(matrix[c][c] / len(part), summary['recall'][c])
    total = sum(matrix[c][c] for c in range(3))
    close(total, summary['correct'])
    close(total / len(idx), summary['accuracy'])
    by_species = defaultdict(list)
    for i in idx:
        by_species[actual[i], panel[i]['species']].append(probs[i][actual[i]])
    macro = [mean(mean(v) for (c, _), v in by_species.items() if c == j) for j in range(3)]
    close(mean(macro), summary['species_macro'])
    for pair, rec in summary.get('pairwise', {}).items():
        chosen = [i for i in idx if panel[i]['gold'] in pair]
        wins = sum(next(x for x in panel[i][method] if x in pair) == panel[i]['gold'] for i in chosen)
        assert rec['wins'] == wins and rec['n'] == len(chosen)
        close(rec['accuracy'], wins / len(chosen))


def reweight(keys, ref, actual, probs):
    groups = defaultdict(lambda: [[], [], []])
    for i, key in enumerate(keys):
        groups[str(key)][actual[i]].append(i)
    assert {k: list(map(len, v)) for k, v in groups.items()} == ref['counts']
    keep = [parts for parts in groups.values() if all(parts)]
    assert sum(len(part) for parts in keep for part in parts) == ref['files']
    weights = [min(map(len, parts)) for parts in keep]
    assert sum(weights) == ref['mass_per_class']
    for method, expected in ref['accuracy'].items():
        score = 0
        for w, parts in zip(weights, keep):
            score += w * mean(mean(probs[i][method][c] for i in part) for c, part in enumerate(parts))
        close(score / sum(weights), expected)


def sources_and_matches(panel, data):
    source = rows('source_check')
    assert Counter(x['panel'] for x in source) == {'earlier': 480, 'reference': 128, 'current': 270}
    for k in ['path','digest','sound_hashes','observation_hashes']:
        values = [h for x in source for h in x[k].split()]
        assert len(values) == len(set(values)) and all(x[k] for x in source)
    old_sp = {x['species'] for x in source if x['panel'] != 'current'}
    current = [x for x in source if x['panel'] == 'current']
    for q,r,sound in zip(current,panel,data):
        assert q['digest'] == sound['digest']
        assert all(q[k] == r[k] for k in ['path','species','taxon'])
        assert int(r['absent_from_608']) == int(r['species'] not in old_sp)
    dates = rows('creation')
    assert [r['path'] for r in dates] == [r['path'] for r in panel]
    since = [date.fromisoformat(r['observation_created_utc']) >= date(2025,4,1) for r in dates]
    for name, summary in load('date_audit').items():
        chosen = [r for r, recent in zip(panel, since)
                  if recent == name.startswith('since') and
                  (not name.endswith('608') or r['absent_from_608'] == '1')]
        assert len(chosen) == summary['n'] and len({r['species'] for r in chosen}) == summary['species']
        sizes = [sum(r['gold'] == g for r in chosen) for g in '123']
        assert sizes == summary['per_class']
        for method, score in summary['methods'].items():
            hits = [sum(r[method][0] == r['gold'] == g for r in chosen) for g in '123']
            assert hits == score['correct_by_class'] and sum(hits) == score['correct']
            close(mean(correct/n for correct,n in zip(hits,sizes)), score['balanced_accuracy'])
    pitch = load('pitch_matches')
    taken = []
    for group in pitch['triplets']:
        idx = [j-1 for j in group['rows_one_based']]
        assert len(idx) == 3 and all(0 <= i < len(data) for i in idx)
        assert [panel[i]['gold'] for i in idx] == list('123')
        freq = [data[i]['direct'][1] for i in idx]
        assert freq == group['median_hz'] and max(freq)**12 <= 2 * min(freq)**12
        taken.extend(idx)
    assert len(taken) == len(set(taken)) == pitch['n']
    assert len({panel[i]['species'] for i in taken}) == pitch['species']
    for k, result in pitch['methods'].items():
        n = [sum(panel[i]['gold'] == c == panel[i][k][0] for i in taken) for c in '123']
        assert result['counts'] == n and result['correct'] == sum(n)
        close(result['accuracy'], sum(n) / len(taken))


def energy_controls(panel, data):
    inputs, result = load('energy_input'), load('energy')
    source = rows('source_check')
    for group,label in [('reference','reference'),('test','current')]:
        assert [(q['path'],q['digest']) for q in inputs[group]] == [
            (q['path'],q['digest']) for q in source if q['panel'] == label]
    digits = []
    for q in inputs['test']:
        counts = [sum(ref['removed'][j] <= v for ref in inputs['reference']) for j,v in enumerate(q['removed'])]
        digits.append(''.join(str(min(9,n*10//128)) for n in counts))
    assert digits == result['energy_deciles']
    for name,score in result['methods'].items():
        words = digits if name == 'energy' else [r[name][-4:] for r in data]
        for label in ['all','absent_608']:
            byclass = defaultdict(list)
            ties = 0
            for word,q in zip(words,panel):
                if label == 'absent_608' and q['absent_from_608'] != '1':
                    continue
                values = {'1':word[1],'2':word[-1],'3':word[0]}
                best = [k for k,v in values.items() if v == max(values.values())]
                byclass[q['gold']].append(int(q['gold'] in best) / len(best))
                ties += len(best) > 1
            assert ties == score[label]['ties']
            close(mean(mean(v) for v in byclass.values()),score[label]['accuracy'])
            for k,recall in enumerate(score[label]['recall'],1):
                close(mean(byclass[str(k)]),recall)


def main():
    if not __debug__:
        raise RuntimeError('Run Python without optimization so checks remain enabled.')
    hashes()
    data, paths = load('evidence'), load('manifest')
    assert len(paths) == len(set(paths)) == 270 and paths == [r['path'] for r in data]
    verify_evidence(data)
    blind = decode(data)
    panel, result, details = rows('scored'), load('summary'), load('details')
    assert len(panel) == 270 and tuple(result['classes']) == ANIMALS
    for b, r in zip(blind, panel):
        assert b.items() <= r.items() and r['source'] == 'inaturalist'
        assert r['taxon'] == ANIMALS[int(r['gold'])-1]
    sources_and_matches(panel, data)
    energy_controls(panel, data)
    actual = [int(q['gold'])-1 for q in panel]
    species = Counter(r['species'] for r in panel)
    assert len(species) == 228 and max(species.values()) <= 4
    assert sorted(Counter(actual).values()) == [90]*3
    probs = [class_probs(b, d) for b, d in zip(blind, data)]
    bj = [sum(map(int, r['perch'][:2])) for r in data]
    flag = [int(v >= 9) for v in bj]
    band = [bisect_right([1000, 2000, 4000], r['direct'][1]) for r in data]
    for name, info in result['strata'].items():
        idx = [i for i,r in enumerate(panel) if {
            'all': True, 'absent_608': r['absent_from_608'] == '1', 'shared_608': r['absent_from_608'] == '0',
            'outside_earlier': r['in_earlier_panels'] == '0', 'inside_earlier': r['in_earlier_panels'] == '1'
        }[name]]
        assert len(idx) == info['n'] and len({panel[i]['species'] for i in idx}) == info['species']
        assert [sum(actual[i] == c for i in idx) for c in range(3)] == info['per_class']
        cells = [[sum(flag[i] == value and actual[i] == c for i in idx) for c in range(3)] for value in [0, 1]]
        assert cells == result['binary_bound'][name]['counts']
        close(sum(map(max, cells)) / len(idx), result['binary_bound'][name]['ceiling'])
        for k, val in result['methods'].items():
            compare(val[name], panel, idx, [p[k] for p in probs], actual, k)
            if name in result['contrasts'].get(k, {}):
                delta = mean(probs[i]['perch_full'][actual[i]] - probs[i][k][actual[i]] for i in idx)
                close(delta, result['contrasts'][k][name]['delta'])
    for k, keys in [('perch_sum', bj), ('perch_two_digits', [d['perch'][:2] for d in data]), ('frequency_band', band)]:
        reweight(keys, result['matched'][k], actual, probs)
    for k, keys in [('sum_and_band', bj), ('binary_and_band', flag)]:
        reweight([f'{v}-{b}' for v,b in zip(keys, band)], details['joint'][k], actual, probs)
    for k, sub in details['comparisons'].items():
        for c, rec in sub.items():
            pairs = [(r['perch_full'][0], r[k][0], r['gold']) for r in panel if c == '0' or r['gold'] == c]
            assert rec['n'] == len(pairs) and rec['same'] == sum(a == b for a,b,y in pairs)
            assert rec['primary_only'] == sum(a == y != b for a,b,y in pairs)
            assert rec['comparison_only'] == sum(b == y != a for a,b,y in pairs)
            assert rec['neither_on_disagreement'] == sum(len({a,b,y}) == 3 for a,b,y in pairs)
    assert result['repeat']['agree'] == details['comparisons']['perch_repeat']['0']['same']
    assert result['repeat']['both_right'] == sum(r['perch_full'][0] == r['perch_repeat'][0] == r['gold'] for r in panel)
    print('Verified 5,670 edit deciles, 2,160 prompted rows and rankings, 270 labels in the saved table,')
    print('five subsets, three rules, confusion counts, pair rankings, paired differences and five balancing checks.')
    print('Checked 878 source rows, three date subsets, 40 matched triplets and four fixed band rules.')


if __name__ == '__main__':
    main()
