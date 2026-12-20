"""Read the same five vectors in different frames and test constant-word query pairs."""
import sys
from functools import lru_cache
import numpy as np
from scipy.special import logsumexp
from layout import (F, ROOT, H, ISOLATE, WORDS, ARMS, check, freeze, jread, existing,
                    input_cases, Challenge, arrange, OpenReader, write)


class Words(OpenReader):
    @lru_cache(maxsize=1)
    def probe(self):
        ids = self.toks(ISOLATE)
        pos, = np.flatnonzero(ids == self.token(' @'))
        options = [self.token(space + word) for space in ('', ' ') for word in WORDS]
        assert len(set(options)) == 16
        return self.embed(ids), pos, options

    def isolate(self, v):
        template, marker, options = self.probe()
        x = template.copy()
        x[marker] = v
        z = self.forward(x).astype(float)
        top = int(np.argmax(z))
        return dict(slot_sha=H(v.tobytes()), vector_sha=H(x.tobytes()), top=top,
                    piece=self.piece(top).decode(errors='replace'), choices=options,
                    logits=z[options].tolist(), full_max=float(z[top]), lognorm=float(logsumexp(z)))

    def longer(self, order, v, previous):
        r = self.run('memory', order, v, True)
        if previous is not None:
            assert r['vector_sha'] == previous['vector_sha'] and r['top'] == previous['top']
            np.testing.assert_allclose(r['logits'], previous['logits'], rtol=0, atol=1e-5)
        r['outcome'] = 'invalid'
        r['extra'] = []
        if r['prediction'] < 0:
            return r
        template, where, _, _ = self.blank_input('memory', order)
        x = template.copy()
        x[where] = v
        ids = [r['top'], r['next_token']]
        r['outcome'] = 'limit'
        for step in range(5):
            token = ids[-1]
            if self.lib.is_end(token):
                r['outcome'] = 'trailing_space' if step else 'immediate'
                break
            piece = self.piece(token).decode(errors='replace')
            if not piece.isspace():
                r['outcome'] = 'continued'
                r['word'] = piece
                break
            if step < 4:
                token = int(self.forward(np.vstack([x, self.embed(ids)])).argmax())
                r['extra'].append([token, self.piece(token).decode(errors='replace')])
                ids.append(token)
        return r


def plan():
    check(F / 'geometry.sha256')
    freeze(F / 'plan.sha256', [F / 'geometry.sha256', F / 'run_words.py', F / 'measure.py'])


def run():
    plan()
    native = arrange.vocab()
    previous = existing(ROOT / 'speak/outputs.jsonl')
    path = F / 'observed.jsonl'
    design = jread(F / 'design.json')
    probe = Challenge(native)
    pending = existing(path)
    done = []
    with Words() as net, path.open('a') as fp:
        def ask(key, v, fn):
            done.append(key)
            if key in pending:
                assert pending.pop(key)['slot_sha'] == H(v.tobytes())
                return
            r = fn()
            assert r['slot_sha'] == H(v.tobytes())
            write(fp, dict(key=key, **r))
        for j, name in enumerate(WORDS):
            assert np.array_equal(net.row(net.token(' ' + name)), native[j])
            ask(('literal', name), native[j], lambda: net.isolate(native[j]))
        for i, (k, order, frames, _) in enumerate(input_cases(), 1):
            record = design[k[1]]
            assert record['binding'] == order and record['domain'] == k[0]
            for tag, signature in record['hashes'].items():
                assert H(frames[tag].tobytes()) == signature
            for a in ARMS:
                val = frames[a]
                old = previous.get((*k, a))
                assert (old is None) == (a == 'rigid_other')
                ask((*k, a), val, lambda: net.longer(order, val, old))
            actual = frames['rigid']
            for j, v in enumerate(actual):
                ask((*k, 'repeat_' + str(j)), v, lambda: net.isolate(v))
            info, queries = probe.probe(actual[:4])
            assert info == record['pair']
            if queries is not None:
                for j, v in enumerate(queries):
                    ask((*k, 'artificial_' + str(j)), v, lambda: net.isolate(v))
                    x = actual.copy()
                    x[-1] = v
                    assert np.array_equal(x[:4], actual[:4])
                    ask((*k, 'lookup_' + str(j)), x, lambda: net.run('knn', order, x, True))
            if i == 1 or i % 20 == 0:
                print(i, '/640', net.report(), flush=True)
    assert not pending and list(existing(path)) == done
    freeze(F / 'observed.sha256', [F / 'plan.sha256', path])
    print('All interventions complete', len(done))


if __name__ == '__main__':
    plan() if 'plan' in sys.argv else run()
