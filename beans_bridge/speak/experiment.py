"""Select wording on artificial cases and replay the original five sound vectors."""
import functools
import json
import sys
from collections import Counter

import numpy as np
from scipy.special import logsumexp
from common import check, freeze, save, jread, H, ROOT
from prompt import (HERE, ALPHABET, PATTERN, QUESTION, STYLES, VIEWS, Reader,
                    layout, inspect, simulations, animals)


def plan():
    check(ROOT / 'free/scores.sha256')
    inspected = inspect()
    p = HERE / 'layouts.json'
    if p.exists():
        assert jread(p) == inspected
    else:
        save(p, inspected)
    deps = [ROOT / f for f in ('free/scores.sha256', 'docs/unrestricted.md', 'bridge/vectors.py',
                              'bridge/glimmer.py', 'free/read.py', 'orient/arrange.py')]
    freeze(HERE / 'plan.sha256', [p, HERE / 'prompt.py', HERE / 'experiment.py', HERE / 'grade.py', *deps])


class OpenReader(Reader):
    @functools.lru_cache(maxsize=128)
    def blank_input(self, style, binding):
        raw, ids, pos, keys = layout(self, style, binding)
        return self.embed(ids), pos, keys, H(raw)

    def run(self, style, binding, v, end):
        base, pos, keys, label = self.blank_input(style, binding)
        x = base.copy()
        x[pos] = v
        z = self.forward(x).astype(float)
        logits = z[keys]
        norm = float(logsumexp(z))
        top = int(z.argmax())
        first = keys.index(top) if top in keys else -1
        data = dict(style=style, order=binding, prompt=label, tokens=len(x), vector_sha=H(x.tobytes()),
                    slot_sha=H(v.tobytes()), choices=keys, lognorm=norm, logits=logits.tolist(),
                    mass=float(np.exp(logsumexp(logits)-norm)), forced=int(logits.argmax()),
                    top=top, piece=self.piece(top).decode(errors='replace'), prediction=first)
        if end and first >= 0:
            nxt = int(self.forward(np.vstack([x, self.row(top)])).argmax())
            data.update(next_token=nxt, stopped=bool(self.lib.is_end(nxt)), next_piece=self.piece(nxt).decode(errors='replace'))
        return data


def existing(path):
    rows = {}
    if path.exists():
        with path.open() as f:
            for r in map(json.loads, f):
                key = tuple(r['key'])
                assert key not in rows
                rows[key] = r
    return rows


def write(out, entry):
    print(json.dumps(entry, allow_nan=False, separators=(',', ':')), file=out, flush=True)


def pilot(g):
    path = HERE / 'pilot.jsonl'
    done = existing(path)
    results = {s: [] for s in STYLES}
    with path.open('a') as f:
        for i, order, x, n in simulations():
            for s in STYLES:
                key = i, s
                if key in done:
                    row = done.pop(key)
                    assert row['order'] == order and row['slot_sha'] == H(x.tobytes())
                else:
                    row = dict(key=key, **g.run(s, order, x, False))
                    write(f, row)
                results[s].append((row['prediction'] == n, row['prediction'] >= 0,
                                   np.exp(row['logits'][n] - row['lognorm']), row['forced'] == n))
            if (i + 1) % 24 == 0:
                print('pilot', i+1, g.report())
    assert not done and len(existing(path)) == 96 * len(STYLES)
    outcomes = {s: dict(zip(('accuracy', 'valid', 'probability', 'forced'), np.mean(r, axis=0).tolist()))
                for s, r in results.items()}
    def best(choices):
        return min(choices, key=lambda s: (-outcomes[s]['accuracy'], -outcomes[s]['probability'], s))
    pick = dict(primary=best(STYLES), pattern=best(PATTERN), user=best(QUESTION), pilot=outcomes)
    target = HERE / 'selection.json'
    if target.exists():
        assert jread(target) == pick
    else:
        save(target, pick)
    freeze(HERE / 'selection.sha256', [path, target, HERE / 'plan.sha256'])
    print('pilot choices', pick['primary'], pick['pattern'], pick['user'])
    return pick


def views(pick, order, changed):
    yield 'shuffled', 'copy', order, 'rigid'
    yield 'specific', 'reuse', ALPHABET, 'rigid'
    yield 'both', 'reuse', order, 'rigid'
    for kind in ('pattern','user'):
        yield kind, pick[kind], order, 'rigid'
    yield 'remap', pick['primary'], changed, 'rigid'
    for v in VIEWS[1:]:
        yield v, pick['primary'], order, v


def run(g, pick):
    path = HERE / 'outputs.jsonl'
    old = existing(path)
    seen = []
    for_seen = Counter()
    with path.open('a') as f:
        for i, (key, order, changed, clips) in enumerate(animals(), 1):
            cache = {}
            # Check every original digest against the previously measured space.
            for view in VIEWS:
                v, previous = clips[view]
                raw, pos, _, sha = g.blank_input('copy', ALPHABET)
                origin = raw.copy()
                origin[pos] = v
                assert sha == previous['input_sha'] and H(origin.tobytes()) == previous['vector_sha']
            for tag, style, binding, view in views(pick, order, changed):
                k = (*key, tag)
                seen.append(k)
                v = clips[view][0]
                slot_sha = H(v.tobytes())
                stop = view == 'rigid' and style in [pick['user'], pick['pattern']] and binding == order
                signature = style, binding, view
                if k in old:
                    stored = old.pop(k)
                    assert stored['slot_sha'] == slot_sha and stored['order'] == binding and stored['style'] == style
                    cache[signature] = {t:b for t,b in stored.items() if t not in ('key','view')}
                    continue
                if signature not in cache:
                    cache[signature] = g.run(style, binding, v, stop)
                else:
                    for_seen['reused_exact'] += 1
                response = cache[signature]
                assert response['slot_sha'] == slot_sha
                if stop and response['prediction'] >= 0:
                    assert 'stopped' in response
                write(f, dict(key=k, view=view, **response))
            if i == 1 or i % 40 == 0:
                print(i, '/ 640', g.report(), dict(for_seen))
    assert not old and len(seen) == 640*11 and list(existing(path)) == seen
    freeze(HERE / 'outputs.sha256', [path, HERE / 'selection.sha256'])


if __name__ == '__main__':
    if 'plan' in sys.argv:
        plan()
    else:
        check(HERE / 'plan.sha256')
        with OpenReader() as g:
            chosen = pilot(g)
            run(g, chosen)
