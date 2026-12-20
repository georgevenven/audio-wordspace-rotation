"""Validate all input geometry before scoring a single language response."""
from common import *
import sys
from collections import defaultdict
sys.path.insert(0,str(ROOT/'span'))
from sample import samples,change,Z,J,B
from carrier import CODES,MODEL,gguf,mix
from play import board,board_setup,BOARDS
from token_check import Vocabulary
from rotate import Carrier,audit
import numpy as np

E=ROOT/'orient'
PRIMARY=['lake','salt','rope','tank']
SECOND=['pen','wood','soap','moon']
NATIVE=5.131447792053223
CASES={'beans':['rigid','native_gain','random_gain','subspace','radius','translated','rigid_other',
                'translated_other','shift','broken','broken_t','cycle','cycle_t'],
       'speech':['rigid','translated','broken','broken_t','grid','grid_shift','grid_broken',
                 'grid_t','grid_t_shift','grid_t_broken']}


def words():
    bank=gguf.GGUFReader(str(ROOT/'models'/MODEL))
    t=next(r for r in bank.tensors if r.name=='token_embd.weight')
    with Vocabulary() as v:
        for b in BOARDS:board_setup(v,b)
        ids=[v.token(' '+w) for w in PRIMARY+SECOND]
    return np.stack([gguf.dequantize(t.data[i:i+1],t.tensor_type)[0] for i in ids])


def vocab():
    return np.load(E/'keys.npy',allow_pickle=False)


def experiments(study,anchors):
    speech_cache=None
    for g,k,x,basis in samples():
        if (g=='speech')!=(study=='speech'):continue
        v=change(x,'span',basis)
        if g=='speech':
            if speech_cache is None:speech_cache=Carrier(v[:4],anchors[:4])
            primary=speech_cache
        else:primary=Carrier(v[:4],anchors[:4])
        yield g,k,v,primary


def package(v,primary,anchors,study):
    def scale(x,a=5*NATIVE):return x.astype('f')*a
    def cycle(x):return np.vstack([np.roll(x[:4],1,axis=0),x[4]])
    r=primary.place(v)
    b=primary.place(v,broken=True)
    slots=dict(rigid=scale(r),translated=primary.translate(r),broken=scale(b),broken_t=primary.translate(b))
    if study=='beans':
        second=Carrier(v[:4],anchors[4:])
        out=second.place(v)
        shifted=Carrier(v[:4],anchors[:4],shift=1)
        slots.update(native_gain=scale(r,NATIVE),random_gain=scale(mix(v,1000),NATIVE),
                     subspace=scale(primary.place(v,rotate=True)),radius=scale(r,float(primary.radius)),
                     rigid_other=scale(out),translated_other=second.translate(out),shift=scale(shifted.place(v)),
                     cycle=cycle(slots['rigid']),cycle_t=cycle(slots['translated']))
    else:
        slots.update(grid=slots['rigid'],grid_shift=slots['rigid'],grid_broken=slots['broken'],
                     grid_t=slots['translated'],grid_t_shift=slots['translated'],grid_t_broken=slots['broken_t'])
    assert set(slots)==set(CASES[study])
    for k in CASES[study]:
        assert slots[k].shape==(5,6656) and slots[k].dtype==np.float32
        yield k,slots[k]


def main():
    for path in [Z/'audit.sha256',B/'selection.sha256',J/'inputs.sha256']:check(path)
    anchors=words()
    file=E/'keys.npy'
    if file.exists():np.testing.assert_array_equal(vocab(),anchors)
    else:np.save(file,anchors)
    stats=defaultdict(Counter);errors=defaultdict(list)
    for study in ['beans','speech']:
        first=None
        for i,(g,k,v,primary) in enumerate(experiments(study,anchors)):
            if g=='speech':
                if first is None:first=primary
                assert primary is first
            for a,b in audit(v,primary).items():errors[a].append(b)
            if g!='speech':
                for x in [Carrier(v[:4],anchors[4:]),Carrier(v[:4],anchors[:4],shift=1)]:
                    for a,b in audit(v,x).items():errors[a].append(b)
            rotated=np.roll(v[:4],1,axis=0)
            other=Carrier(rotated,anchors[:4])
            np.testing.assert_allclose(primary.input,other.input,rtol=0,atol=1.e-12)
            for name,val in package(v,primary,anchors,study):
                assert np.isfinite(val).all()
                stats[g][name]+=1
        print(study,i+1,'complete')
        assert i+1==(640 if study=='beans' else 1639)
    info=dict(words=[PRIMARY,SECOND],counts=stats,worst_error={k:max(v) for k,v in errors.items()})
    print('largest error',info['worst_error'])
    save(E/'audit.json',info)
    freeze(E/'audit.sha256',[E/'audit.json',file,Path(__file__),E/'rotate.py',ROOT/'docs/orientation.md',
                            Z/'audit.sha256',B/'selection.sha256',J/'inputs.sha256',ROOT/'bridge/token_check.py'])


if __name__=='__main__':main()

