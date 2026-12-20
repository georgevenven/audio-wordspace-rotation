"""Select the vocabulary on synthetic records. No benchmark answer is loaded here."""
from functools import lru_cache
import json
import sys
import numpy as np
from scipy.special import logsumexp
from vectors import Vectors
from layout import (ROOT, HOME, LETTERS, EPISODE, REPLIES, check, freeze, H, jread, save, SETS, token_record,
                    question_bank, make_signal, configurations, pilots, schedule)


class TaxonReader(Vectors):
    @lru_cache(maxsize=384)
    def template(self, config, question, symbols):
        ids, locations, keys, tag = token_record(self, config, question, symbols)
        return self.embed(ids), locations, keys, tag

    def evaluate(self, config, question, symbols, signal, finish, previous):
        start, locations, keys, tag = self.template(config, question, symbols)
        x = start.copy()
        x[locations] = signal
        identity = dict(config=config, prompt=tag, slots=H(signal.tobytes()), inputs=H(x.tobytes()),
                        choices=keys, tokens=len(x))
        if previous is not None:
            assert all(previous[k] == value for k, value in identity.items())
            return previous
        raw = self.forward(x).astype(float)
        logits = raw[keys]
        top = int(np.argmax(raw))
        norm = float(logsumexp(raw))
        item = dict(**identity, top=top, piece=self.piece(top).decode(errors='replace'),
                    first=keys.index(top) if top in keys else -1, legal=int(np.argmax(logits)),
                    logits=logits.tolist(), lognorm=norm, mass=float(np.exp(logsumexp(logits) - norm)))
        if finish and item['first'] >= 0:
            nxt = int(self.forward(np.vstack((x, self.row(top)))).argmax())
            item.update(second=nxt, stopped=bool(self.lib.is_end(nxt)), next_piece=self.piece(nxt).decode(errors='replace'))
        return item


def load(path):
    items = {}
    if path.exists():
        with path.open() as f:
            for row in map(json.loads, f):
                key = tuple(row['key'])
                assert key not in items
                items[key] = row
    return items


def use(net, old, fp, key, *args):
    prior = old.pop(key, None)
    row = net.evaluate(*args, prior)
    if prior is None:
        row['key'] = list(key)
        print(json.dumps(row, allow_nan=False, separators=(',', ':')), file=fp, flush=True)
    return row


def choose(net, vectors):
    path = HOME / 'artificial.jsonl'
    old = load(path)
    tasks, _ = question_bank()
    scores = {}
    with path.open('a') as stream:
        for config in configurations():
            values = []
            for tag, mass, gold in pilots():
                signal = make_signal(mass, config, vectors)
                for t, phrase in tasks.items():
                    key = (config, tag, t)
                    val = use(net, old, stream, key, config, phrase, REPLIES, signal, False)
                    target = gold[t]
                    assert val['first'] == -1 or val['piece'] == REPLIES[val['first']]
                    values.append((val['first'] == target, np.exp(val['logits'][target] - val['lognorm']),
                                   val['legal'] == target, val['first'] != -1))
            assert len(values) == 128
            scores[config] = np.mean(values, axis=0).tolist()
            print('artificial', config, scores[config][:2], net.report())
    assert not old and len(load(path)) == 3072
    def winner(size):
        return min((k for k in scores if k.startswith(size)), key=lambda k: (-scores[k][0], -scores[k][1], k))
    selected = dict(four=winner('4'), one=winner('1'), scores=scores,
                    columns=['free_correct', 'reference_probability', 'legal_correct', 'free_valid'])
    focus = HOME / 'choice.json'
    if focus.exists():
        assert jread(focus) == selected
    else:
        save(focus, selected)
    freeze(HOME / 'choice.sha256', [HOME / 'plan.sha256', focus, path])
    print('Using', selected['four'], selected['one'])
    return selected


def run():
    plan()
    vectors = np.load(HOME / 'tags.npy', allow_pickle=False)
    path = HOME / 'responses.jsonl'
    old = load(path)
    with TaxonReader() as net:
        for i, tags in enumerate(SETS):
            np.testing.assert_array_equal(vectors[i], net.embed([net.token(' ' + q) for q in tags + ('none',)]))
        condition = choose(net, vectors)
        with path.open('a') as fp:
            for i, (key, *args) in enumerate(schedule(condition, vectors), 1):
                row = use(net, old, fp, key, *args)
                if row['first'] != -1:
                    assert row['piece'] == args[2][row['first']]
                if i % 250 == 0:
                    print('natural', i, net.report())
    assert not old and len(load(path)) == i
    freeze(HOME / 'responses.sha256', [HOME / 'choice.sha256', path])
    print('Locked', i, 'natural outputs')


def plan():
    check(HOME / 'inputs.sha256')
    freeze(HOME / 'plan.sha256', [HOME / 'inputs.sha256', HOME / 'ask.py', HOME / 'grade.py',
                                  ROOT / 'sparse/grade.py', ROOT / 'tools/read.cpp'])


if __name__ == '__main__':
    plan() if 'plan' in sys.argv else run()
