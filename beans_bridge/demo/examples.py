"""Package the first example per task, always using the original shuffled order."""

from raw_lookup import *
from common import check, jread, save, D
from run import dataset


def build():
    check(ROOT / 'induction/predictions.sha256')
    check(ROOT / 'span/beans.sha256')
    demo = {}
    vectors = {}
    for g, k, i, x in dataset():
        if i:
            continue
        demo[g] = dict(id=k, reads={m: {} for m in MODES})
        vectors[g] = x
    assert len(demo) == 4
    sources = ['induction/predictions.jsonl', 'span/beans.jsonl']
    for path in sources:
        for line in (ROOT / path).open():
            record = json.loads(line)
            group, key, *parts = record['key']
            if key != demo[group]['id']:
                continue
            mode, arm = parts if len(parts) == 2 else ['span', parts[0]]
            if arm not in ('s100', 's101', 's102'):
                continue
            seed = int(arm[1:])
            signal = prepare(vectors[group], mode)
            assert digest(signal) == record['signal_sha']
            info = {key: record[key] for key in ('signal_sha', 'top', 'logits', 'vector_sha', 'input_sha')}
            info['slot_sha'] = digest(slots(signal, seed))
            demo[group]['reads'][mode][str(seed)] = info
    assert all(len(part) == 3 for d in demo.values() for part in d['reads'].values())
    save(HERE / 'examples.json', demo)
    np.savez(HERE / 'examples.npz', **vectors)


if __name__ == '__main__':
    build()

