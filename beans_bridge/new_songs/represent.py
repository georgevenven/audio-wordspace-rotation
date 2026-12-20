"""Unlabelled alternative acoustic directions, automatic intervals and frozen streams."""
import sys
from pathlib import Path

import numpy as np

from common import ROOT,H,check,save,jread,freeze,hashfile
from select_audio import F,PILOT,CACHE,load,dataset,backend,spec
sys.path[:0]=[str(ROOT/d) for d in ('song_gate','song_states','syllables')]
from acoustics import bounds,anchors,all_poles,synthetic,detect,unit
from rotation import FullMap,GAIN,make,mirrors
from read_frames import CONTROL,vocabulary
from token_check import Vocabulary
from vectors import MODEL,gguf

SLOTS=CACHE/'signals'
POLES=('frequent','null')


def words():
    bank=np.load(PILOT/'words.npy')
    file=gguf.GGUFReader(str(ROOT/'models'/MODEL))
    tensor=next(t for t in file.tensors if t.name=='token_embd.weight')
    with Vocabulary() as v:
        ids=vocabulary(v)[:48]
    data=np.stack([gguf.dequantize(tensor.data[i:i+1],tensor.tensor_type)[0] for i in ids])
    np.testing.assert_array_equal(data[:24],bank)
    return data[:24],data[24:]


def rotated(z,anchors,alt_words,gain):
    m=FullMap(z[np.asarray(anchors)],alt_words,center=True,seed=2001)
    x=z.astype(float)-m.origin
    rng=np.linalg.norm(x,axis=1)
    assert abs(GAIN/np.median(rng)-gain)<1.e-9
    base=m.pad(x)
    plain=(gain*base).astype('f')
    oriented=(gain*mirrors(base,m.mirrors)).astype('f')
    return plain,oriented


def means(x,times):
    if len(times)==0:
        return np.empty((0,x.shape[1]),dtype='f')
    return np.stack([x[int(u)//5:int(v)//5].astype(float).mean(0) for u,v in times]).astype('f')


def process(c,row,model,first,other):
    x=load(c)
    s=spec(row)
    assert H(s.tobytes())==row['signal']
    slots,geometry=make(x,first)
    blank=synthetic(model,s)
    raw=x.astype(float)
    levels={name:(raw-p)@d for name,(p,d) in all_poles(raw,blank) if name in POLES}
    times={'energy':detect(s),**{k:bounds(v) for k,v in levels.items()}}
    plain,second=rotated(x,geometry['anchors'],other,geometry['gain'])
    ref=times['energy']
    fields=dict(full=slots['full'],random=slots['random'],primary=means(slots['full'],ref),
                control=means(slots['random'],ref),alternative=means(second,ref),
                baseline=means(plain,ref),**{k:means(slots['full'],v) for k,v in times.items() if k!='energy'})
    native=fields['primary']
    delta={}
    for tag in ('control','alternative','baseline'):
        # Compare independent pairs of aggregated slots. No comparison becomes an input.
        v=fields[tag].astype(float)
        a=native.astype(float)
        delta[tag]=float(np.max(abs(np.linalg.norm(np.diff(v,axis=0),axis=1)-
                              np.linalg.norm(np.diff(a,axis=0),axis=1)))/GAIN)
        assert delta[tag]<1e-6
    target=SLOTS/(c+'.npz')
    if not target.exists():
        with target.with_suffix('.partial').open('wb') as f:
            np.savez(f,**fields)
        target.with_suffix('.partial').replace(target)
    receipts={k:H(v.tobytes()) for k,v in fields.items()}
    with np.load(target) as f:
        for k,digest in receipts.items():
            assert H(f[k].tobytes())==digest
    return dict(timing=times,signals=receipts,check=delta,geometry=geometry,background=H(blank.tobytes()))


def main():
    SLOTS.mkdir(exist_ok=True,parents=True)
    deps=[F/'features.sha256',PILOT/'geometry.sha256',ROOT/'song_gate/initial.sha256',
          ROOT/'song_groups/inputs.sha256',ROOT/'song_states/inputs.sha256']
    for p in deps:
        check(p)
    records=dataset()
    first,other=words()
    p=F/'representations.json'
    rows=jread(p) if p.exists() else {}
    m=backend()
    for i,(c,data) in enumerate(records.items(),1):
        if c in rows:
            with np.load(SLOTS/(c+'.npz')) as z:
                assert all(H(z[k].tobytes())==h for k,h in rows[c]['signals'].items())
            continue
        info=process(c,data,m,first,other)
        rows[c]=info
        save(p,rows)
        print(i,'/',len(records),c,{k:len(t) for k,t in info['timing'].items()})
    assert len(rows)==90 and sum(len(r['timing']['energy']) for r in rows.values())==2886
    freeze(F/'representations.sha256',[*deps,p,F/'represent.py',ROOT/'docs/song-validation.md'])


if __name__=='__main__':
    main()
