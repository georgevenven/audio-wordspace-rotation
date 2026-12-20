"""Transfer the text-selected heads at the query or downstream in an ordinary chat turn."""
from functools import lru_cache
import ctypes as ct
import sys
import time

import numpy as np
from scipy.special import logsumexp

from common import ROOT, H, jread, save, check, freeze
sys.path.insert(0,str(ROOT/'speak'))
from experiment import existing, write
from prompt import MIX, animals, layout
from vectors import MODEL, Vectors, gguf
from token_check import Vocabulary

F = ROOT/'pathway'
FRAMES = ('random','rigid')
GROUPS = ('selected','matched','mass')
SITES = dict(query=(175,176),last=(203,204),after=(176,204),both=(175,204))
FULL = np.ones((52,32),np.uint8)
FP,IP,UP = (ct.POINTER(t) for t in (ct.c_float,ct.c_int,ct.c_uint8))
SHAPE = (52,29,32,128)


def ptr(a,typ=FP):
    if a is None:
        return None
    return a.ctypes.data_as(typ)


def groups():
    old = jread(ROOT/'heads/selection.json')['heads']
    old['mass'] = jread(ROOT/'heads/mass-control.json')['heads']
    masks = {}
    for name in GROUPS:
        z = np.zeros_like(FULL)
        z[tuple(np.asarray(old[name]).T)] = 1
        assert z.sum()==16
        masks[name]=z
    for other in ('matched','mass'):
        assert not np.any(masks['selected']&masks[other])
    return masks


def bindings(vocab):
    reader = gguf.GGUFReader(str(ROOT/'models'/MODEL))
    table = next(t for t in reader.tensors if t.name=='token_embd.weight')
    @lru_cache(None)
    def embed(i):
        return gguf.dequantize(table.data[i:i+1],table.tensor_type)[0]
    data = {}
    for order in MIX:
        raw,ids,where,choices = layout(vocab,'knn',order)
        assert len(ids)==204 and where.tolist()==[163,166,169,172,175]
        data[order] = (np.stack([embed(int(t)) for t in ids]),where,choices,H(raw))
    return data


def inputs(vocab):
    text = bindings(vocab)
    prior = {k[:2]+k[3:]:v for k,v in existing(ROOT/'question/outputs.jsonl').items()
             if k[2]=='pooled' and k[3] in ('rigid','remap','random')}
    assert len(prior)==1920
    for key,order,alt,clips in animals():
        frames,old = {},{}
        for frame in FRAMES:
            signals = clips['span' if frame=='random' else frame][0]
            for shift,order_here in enumerate((order,alt)):
                t = frame+('_shift' if shift else '')
                base,where,choices,label = text[order_here]
                x = base.copy()
                x[where] = signals
                frames[t]=x
                if t=='random_shift':
                    continue
                record = prior.pop((*key,'remap' if shift else frame))
                assert record['slot_sha']==H(signals.tobytes()) and record['order']==order_here
                assert record['choices']==choices and record['prompt']==label
                assert record['vector_sha']==H(x.tobytes())
                old[t]=record
            assert np.array_equal(np.flatnonzero(np.any(frames[frame]!=frames[frame+'_shift'],axis=1)),where[:4]+1)
        assert all((ord(b)-ord(a))%4==1 for a,b in zip(order,alt,strict=True))
        yield key,frames,old,order,alt,text[order][2]
    assert not prior


def plan():
    paths = [ROOT/k for k in ('heads/inputs.sha256','heads/design.sha256','question/outputs.sha256',
                   'speak/plan.sha256','bridge/token_check.py','bridge/vectors.py','metrics.py')]
    for p in paths:
        if p.suffix=='.sha256':
            check(p)
    assert set(groups())==set(GROUPS)
    with Vocabulary() as v:
        entries = {'/'.join(key):{a:H(x.tobytes()) for a,x in frames.items()}
                   for key,frames,*other in inputs(v)}
    assert len(entries)==640
    part = F/'hashes.json'
    if part.exists():
        assert entries==jread(part)
    else:
        save(part,entries,True)
    freeze(F/'inputs.sha256',[*paths,part,F/'hooks.cpp',F/'compile.sh',F/'transfer_sites.py',F/'measure.py',
                                ROOT/'docs/query-site.md'])
    print('Verified',len(entries)*4,'user messages and all control groups.')


class Monitor(Vectors):
    """One serial pass records the required range. Other passes transfer slices of it."""
    def __init__(self):
        self.context=4096
        self.closed=False
        self.lib=lib=ct.CDLL(str(F/'hooks.so'))
        lib.begin_model.argtypes=[ct.c_char_p,ct.c_int]
        lib.tokenize.argtypes=[ct.c_char_p,IP,ct.c_int,ct.c_bool]
        lib.piece.argtypes=[ct.c_int,ct.c_char_p,ct.c_int]
        lib.exchange_range.argtypes=[FP,ct.c_int,ct.c_int,FP,ct.c_int,ct.c_int,ct.c_int,FP,FP,UP]
        self.n=lib.begin_model(str(ROOT/'models'/MODEL).encode(),self.context)
        assert self.n==202048
        self.out=np.empty(self.n,np.float32)
        self.previously=self.tokens=self.calls=self.cached=0
        self.t0=time.monotonic()

    def run(self,x,letters,site='both',donor=None,mask=None):
        assert x.shape==(204,6656) and x.dtype==np.float32 and x.flags.c_contiguous
        if donor is not None:
            assert donor.shape==SHAPE and donor.dtype==np.float32 and donor.flags.c_contiguous
            assert mask.shape==(52,32) and mask.dtype==np.uint8 and mask.flags.c_contiguous
        else:
            assert mask is None
        capture = np.empty(SHAPE,np.float32) if donor is None else None
        rc=self.lib.exchange_range(ptr(x),*x.shape,ptr(self.out),175,*SITES[site],
                                   ptr(capture),ptr(donor),ptr(mask,UP))
        assert rc==0 and np.isfinite(self.out).all(),rc
        if capture is not None:
            assert np.isfinite(capture).all()
        self.tokens+=len(x)
        self.calls+=1
        winner = int(self.out.argmax())
        values = self.out[letters].astype(float)
        mass = float(np.exp(logsumexp(values)-logsumexp(self.out.astype(float))))
        return dict(logits=values.tolist(),mass=mass,token=winner,
                    first=letters.index(winner) if winner in letters else -1),capture


def gap(a,b):
    return float(np.max(np.abs(np.asarray(a['logits'])-np.asarray(b['logits']))))


def test(g,entry,sets,hashes):
    key,frames,old,order,alt,letters=entry
    scores,heads,errors = {},{},{}
    for a,x in frames.items():
        record,h = g.run(x,letters)
        scores[a] = record
        heads[a] = h
        if a in old:
            prior = old[a]
            goal = [prior['logits'][prior['choices'].index(t)] for t in letters]
            errors[a] = gap(record,dict(logits=goal))
            assert errors[a]<.01 and prior['top']==record['token']
    def put(key,receiver,donor,site,mask):
        assert key not in scores
        scores[key] = g.run(frames[receiver],letters,site,heads[donor],mask)[0]
    for receiver in FRAMES:
        donor = receiver+'_shift'
        for site,mask,source,tag,expected in [('both',sets['selected'],receiver,'self',receiver),
                                             ('last',FULL,donor,'full_last',donor),
                                             ('query',FULL,donor,'full_query',None)]:
            name = receiver+'_'+tag
            put(name,receiver,source,site,mask)
            if expected:
                errors[name] = gap(scores[name],scores[expected])
                assert errors[name]<.015 and scores[name]['token']==scores[expected]['token']
        for group,mask in sets.items():
            for site in SITES:
                put('/'.join([receiver,group,site]),receiver,donor,site,mask)
            other = ('rigid' if receiver=='random' else 'random')
            for source in (other,other+'_shift'):
                for site in ('query','last'):
                    put('/'.join([receiver,group,site,source]),receiver,source,site,mask)
    assert len(scores)==58
    return dict(key=key,order=order,alt=alt,letters=letters,hashes=hashes,checks=errors,scores=scores)


def main():
    check(F/'inputs.sha256')
    planned = jread(F/'hashes.json')
    path = F/'outputs.jsonl'
    done = existing(path)
    ordered,sets = [],groups()
    with Monitor() as g,path.open('a') as out:
        for i,entry in enumerate(inputs(g),1):
            key,frames,*other = entry
            ordered.append(key)
            hashes = planned.pop('/'.join(key))
            assert hashes == {tag:H(x.tobytes()) for tag,x in frames.items()}
            if key in done:
                assert done.pop(key)['hashes']==hashes
                continue
            write(out,test(g,entry,sets,hashes))
            if i==1 or i%16==0:
                print('Chat intervention',i,'/',640,g.report())
    assert not done and not planned and len(ordered)==640 and list(existing(path))==ordered
    freeze(F/'outputs.sha256',[F/'inputs.sha256',path])


if __name__=='__main__':
    plan() if 'plan' in sys.argv else main()
