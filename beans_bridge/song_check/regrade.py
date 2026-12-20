"""Offline audit. Everything used below is provided in the archive. Standard library only."""
from collections import defaultdict
from hashlib import sha256
from math import isclose
from pathlib import Path
from statistics import mean
import argparse
import json
import re

HERE = Path(__file__).resolve().parent


def assignment(values):
    """Return a maximum-weight one-to-one pairing by shortest augmenting paths."""
    n = len(values)
    if not n or not values[0]:
        return []
    m = len(values[0])
    assert all(len(row) == m for row in values)
    if n > m:
        return [(j, i) for i, j in assignment(list(zip(*values)))]
    left = [0.] * (n + 1)
    right = [0.] * (m + 1)
    matched = [0] * (m + 1)
    for start in range(1, n + 1):
        matched[0] = start
        via = [None] * (m + 1)
        cost = [float('inf')] * (m + 1)
        visited = set()
        v = 0
        while matched[v]:
            visited.add(v)
            i = matched[v]
            for j, weight in enumerate(values[i - 1], 1):
                if j in visited:
                    continue
                gap = -weight - left[i] - right[j]
                if gap < cost[j]:
                    via[j] = v
                    cost[j] = gap
            d, u = min((cost[j], j) for j in range(1, m + 1) if j not in visited)
            for j in range(m + 1):
                if j in visited:
                    left[matched[j]] += d
                    right[j] -= d
                else:
                    cost[j] -= d
            v = u
        while v:
            parent = via[v]
            matched[v] = matched[parent]
            v = parent
    return [(i - 1, j - 1) for j, i in enumerate(matched[1:], 1) if i]


def match_time(units, reference):
    choices = {}
    for i, (a, b, _) in enumerate(units):
        for j, (s, e, _) in enumerate(reference):
            width = max(b, e) - min(a, s)
            common = min(b, e) - max(a, s)
            if 2 * common > width:
                choices[i, j] = len(units) + len(reference) + 1 + common / width
    if all(len(set(side)) == len(choices) for side in zip(*choices)):
        return list(choices)
    matrix = [[choices.get((i, j), 0) for j in range(len(reference))] for i in range(len(units))]
    return [edge for edge in assignment(matrix) if edge in choices]


def grade(units, n, reference):
    assert n >= len(units)
    hits = match_time(units, reference)
    p = list(dict.fromkeys(item[2] for item in units))
    q = list(dict.fromkeys(item[2] for item in reference))
    count = [[0] * len(q) for _ in p]
    for i, j in hits:
        count[p.index(units[i][2])][q.index(reference[j][2])] += 1
    typed = sum(count[i][j] for i, j in assignment(count))
    def f1(m):
        return 2 * m / (n + len(reference)) if n + len(reference) else 1.
    return dict(timed=len(hits), typed=typed, joint=f1(typed), event=f1(len(hits)))


def parse_intervals(text):
    intervals = []
    motif = None
    errors = 0
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if motif is not None:
            errors += 1
            continue
        mark = re.fullmatch(r'MOTIF\s+([A-Z]+)', s)
        if mark:
            motif = mark[1]
            continue
        row = re.fullmatch(r'([0-9]{1,4})\s+([0-9]{1,4})\s+([A-Z])', s)
        if row:
            a, b = int(row[1]) * 5, int(row[2]) * 5
            if 0 <= a < b <= 5000 and (not intervals or intervals[-1][1] <= a):
                intervals.append([a, b, row[3]])
                continue
        errors += 1
    errors += int(motif is None or len(motif) < 2)
    return intervals, len(intervals), errors


def parse_list(text, order, times):
    n = len(times)
    assert sorted(order) == list(range(n))
    labels = {}
    errors = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        row = re.fullmatch(r'([0-9]{1,4})\s+([A-Z])', line.strip())
        if row:
            item = int(row[1]) - 1
            if 0 <= item < n and item not in labels:
                errors += int(any(j > item for j in labels))
                labels[item] = row[2]
                continue
        errors += 1
    assigned = {order[i]: tag for i, tag in labels.items()}
    return [[*times[j], assigned[j]] for j in sorted(assigned)], n, errors + n - len(assigned)


def recover(clip, item):
    if 'units' in item:
        return item['units'], len(item['units']), 0
    turn = clip['transcripts'][item['source']]
    if 'order' in item:
        times = clip['times'][item['timing']]
        return parse_list(turn['answer'], item['order'], times)
    return parse_intervals(turn['answer'])


def audit(data, show=None):
    totals = defaultdict(list)
    replies = 0
    for key, clip in data.items():
        reference = clip['truth']
        replies += len(clip['transcripts'])
        for method, info in clip['tests'].items():
            units, n, errors = recover(clip, info)
            result = grade(units, n, reference)
            if 'source' in info:
                turn = clip['transcripts'][info['source']]
                result.update(assigned=len(units), proposals=n, strict=int(errors == 0 and turn['ended']))
            for k, expected in info['expected'].items():
                if not isclose(result[k], expected, abs_tol=1.e-10):
                    raise ValueError((key, method, k, result[k], expected))
            totals[clip['set'], method].append(result)
            if show == (key, method):
                print('\n', key, method)
                if 'source' in info:
                    print(clip['transcripts'][info['source']]['answer'])
                print('Scored units in milliseconds', units)
                print('Human intervals in milliseconds', reference)
                print('Scores', result)
    for (study, method), rows in sorted(totals.items()):
        strict = str(sum(v['strict'] for v in rows)) if 'strict' in rows[0] else '—'
        print(f"{study:13} {method:25} {len(rows):3} {strict:>4} "
              f"{mean(v['event'] for v in rows):8.4f} {mean(v['joint'] for v in rows):8.4f}")
    print('Verified', len(data), 'clips,', replies, 'model transcripts and',
          sum(len(t) for t in totals.values()), 'recording-by-method grades.')
    if show and (show[0] not in data or show[1] not in data[show[0]]['tests']):
        raise ValueError('Choose one of the listed cases and methods.')


def sanity():
    assert grade([[0, 40, 'A'], [50, 80, 'A']], 2, [[0, 40, 7], [50, 80, 8]])['joint'] == .5
    assert grade([[0, 40, 'A']], 2, [[0, 40, 7]])['joint'] == 2/3
    assert grade([[0, 40, 'A']], 1, [[0, 80, 7]])['event'] == 0
    assert grade([], 0, [])['joint'] == 1
    assert grade([], 2, [])['joint'] == 0
    assert grade([[0, 60, 'A']], 1, [[0, 50, 2], [0, 60, 3]])['timed'] == 1
    assert parse_intervals('1 5 A\n3 8 B\nMOTIF NONE') == ([[5, 25, 'A']], 1, 1)
    assert parse_list('2 A\n2 B\n1 D', [1, 0], [[0, 1], [3, 5]]) == ([[0, 1, 'A'], [3, 5, 'D']], 2, 2)


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--show', nargs=2, metavar=('RECORDING', 'METHOD'))
    arg = args.parse_args()
    sanity()
    for line in (HERE / 'SHA256SUMS.txt').read_text().splitlines():
        expected, name = line.split('  ', 1)
        if sha256((HERE / name).read_bytes()).hexdigest() != expected:
            raise ValueError('A file has changed. ' + name)
    print('Set           Method                      N Good    Event    Joint')
    audit(json.loads((HERE / 'songs.json').read_text()), tuple(arg.show) if arg.show else None)
