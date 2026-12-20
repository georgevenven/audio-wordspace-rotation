"""Make frozen prompts speak on new answer sets. Every row links to the prior digests."""
from functools import lru_cache
from string import ascii_uppercase
from collections import Counter
import sys
import json

import numpy as np

from common import ROOT, H, jread, check, freeze
from templates import reorder, template, placement, COUNTS
from glimmer import render
from token_check import Vocabulary

sys.path.insert(0,str(ROOT / 'speak'))
from prompt import MIX, prompt
from experiment import existing, write, OpenReader
sys.path[:0] = [str(ROOT/'many'), str(ROOT/'replica')]
import listen as many
import inputs as replica

F = ROOT / 'letters'
ARMS = ['rigid', 'rebinding', 'user', 'random', 'broken']
SOURCES = ['species','esc']
TARGET = {'species':3138,'esc':3200}


class Listener(OpenReader):
    @lru_cache(maxsize=96)
    def blank_input(self, style, binding):
        raw, ids, places, choices = placement(self, render, style, binding)
        return self.embed(ids), places, choices, H(raw)


def check_text():
    current = jread(ROOT/'speak/selection.json')
    assert current['primary'] == current['pattern'] == 'memory' and current['user'] == 'knn'
    with Vocabulary() as model:
        for n in COUNTS:
            assert template(render,'copy',ascii_uppercase[:n]) == many.prompt(n)
            for i in range(n):
                order = reorder(n,i)
                for style in ['copy','memory','knn']:
                    raw, ids, where, keys = placement(model, render, style, order)
                    assert len(ids)<512 and len(set(keys))==n
                    if n==4:
                        assert order==MIX[i] and template(render,style,order)==prompt(style,order)
            print('Verified',n,'cyclic orders and both interfaces at width',n)


def episodes(study):
    if study=='species':
        for k,n,data in many.examples():
            assert data is not None
            yield (str(n),k), n, {a:data[0][a] for a in ('rigid','broken','random')}
    elif study=='esc':
        anchors = replica.vocab()[:4]
        for g,k,model,x in replica.items('esc'):
            views = dict(replica.slots(replica.transform(x),anchors))
            yield (model,k), 4, dict(rigid=views['rigid'],broken=views['broken'],random=views['projected'])
    else:
        raise ValueError(study)


def assign(study):
    # The complete order is preselected without a reference to labels or model outputs.
    rng = np.random.default_rng(664337)
    if study=='species':
        order = {str(n):list(rng.permutation(np.arange(1046) % n)) for n in COUNTS}
    else:
        shared = list(rng.permutation(np.arange(1600) % 4))
        order = {m:shared.copy() for m in replica.ENCODERS['esc']}
    for key,n,values in episodes(study):
        i = int(order[key[0]].pop())
        yield key,n,values,reorder(n,i),reorder(n,i+1)
    assert not any(order.values())


def check_inputs():
    check_text()
    for m in ['many/audit.sha256','replica/inputs.sha256','speak/selection.sha256']:
        check(ROOT/m)
    old = jread(ROOT/'many/audit.json')['rows']
    for study in SOURCES:
        count = Counter()
        hashes = set()
        for (g,k),n,slots,order,alt in assign(study):
            count[g] += 1
            for tag,v in slots.items():
                h = H(v.tobytes())
                hashes.add(h)
                if study=='species':
                    assert old[k]['signals'][tag]==h
            assert slots['rigid'].shape == (n+1,6656)
            assert all(x!=y for x,y in zip(order,alt))
        assert sum(count.values())==TARGET[study]
        print(study, count, len(hashes), 'distinct slot digests')


def plan():
    check_inputs()
    freeze(F/'plan.sha256',[ROOT/k for k in ('many/audit.sha256','replica/inputs.sha256',
        'speak/selection.sha256','docs/letters-transfer.md','letters/transfer.py','letters/templates.py',
        'letters/measure.py','many/listen.py','replica/inputs.py','speak/experiment.py')])


def load_previous(study):
    if study=='species':
        check(ROOT/'many/output.sha256')
        return {(str(v['n']),k):{a:dict(slot=r['slots'],full=r['input']) for a,r in v['arms'].items()}
                for k,v in many.stored().items()}
    check(ROOT/'replica/esc.sha256')
    data = {}
    for row in map(json.loads,(ROOT/'replica/esc.jsonl').open()):
        g,k,model,arm = row['key']
        if arm not in ('projected','rigid','broken'):
            continue
        label = 'random' if arm=='projected' else arm
        data.setdefault((model,k),{})[label] = dict(slot=row['slot_sha'],full=row['vector_sha'],logits=row['logits'])
    return data


def run(study):
    check(F/'plan.sha256')
    previous = load_previous(study)
    path = F / (study+'.jsonl')
    completed = existing(path)
    seen = []
    with Listener() as g, path.open('a') as out:
        for i, (key,n,slots,order,alt) in enumerate(assign(study),1):
            prior = previous.pop(key)
            base, places, _, _ = g.blank_input('copy',ascii_uppercase[:n])
            for tag,v in slots.items():
                assert prior[tag]['slot']==H(v.tobytes())
                x = base.copy()
                x[places] = v
                assert prior[tag]['full']==H(x.tobytes())
            row = dict(key=key,n=n)
            seen.append(key)
            if key in completed:
                rec = completed.pop(key)
                assert rec['n']==n
                if study=='esc':
                    assert rec['original']['vector_sha']==prior['rigid']['full']
                for tag in ARMS:
                    canonical = tag if tag in slots else 'rigid'
                    assert rec[tag]['slot_sha']==prior[canonical]['slot']
                    assert rec[tag]['order']==(alt if tag=='rebinding' else order)
                continue
            if study=='esc':
                row['original'] = g.run('copy',ascii_uppercase[:n],slots['rigid'],False)
                assert row['original']['vector_sha']==prior['rigid']['full']
                np.testing.assert_allclose(row['original']['logits'],prior['rigid']['logits'],atol=.003,rtol=0)
            for tag in ARMS:
                style = 'knn' if tag=='user' else 'memory'
                binding = alt if tag=='rebinding' else order
                row[tag] = g.run(style,binding,slots.get(tag,slots['rigid']),False)
            write(out,row)
            if i==1 or i%100==0:
                print(i, '/', TARGET[study], g.report())
    assert not previous and not completed and list(existing(path))==seen and len(seen)==TARGET[study]
    specific = 'many/output.sha256' if study=='species' else 'replica/esc.sha256'
    freeze(F/(study+'.sha256'),[path,F/'plan.sha256',ROOT/specific])


if __name__=='__main__':
    if sys.argv[1]=='test':
        check_inputs()
    elif sys.argv[1]=='plan':
        plan()
    else:
        run(sys.argv[1])
