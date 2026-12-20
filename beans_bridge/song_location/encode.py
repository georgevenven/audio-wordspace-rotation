"""Re-encode the same spectrogram after moving every sound to a new positional index."""
import sys
import numpy as np

from common import ROOT,H,hashfile,jread,save,freeze,check
sys.path.insert(0,str(ROOT/'new_songs'))
from select_audio import F as NEW,CACHE as SOURCE_CACHE,PILOT,load,spec,dataset,backend
from extract import COMPLETE,SOURCE,FRAME
from rotation import FullMap,unit,mirrors,load as old_slots

F=ROOT/'song_location'
CACHE=ROOT/'cache/song_location'
WIDTH=50
K=250
LETTERS='ABCD'


def clips():
    yield from COMPLETE
    yield from dataset()


def layout(c):
    offset=25+int(H('ordinal-match/'+c)[:8],16)%151
    starts=[j*K+offset for j in range(4)]
    keys=sorted(LETTERS,key=lambda k:H('seek-order-'+c+'-'+k))
    return starts,keys


def raw(c):
    if c in COMPLETE:
        return np.load(SOURCE/'cache'/(c+'.npy')),np.load(FRAME)[c]
    return spec(dataset()[c]),load(c)


def reference(c):
    if c in COMPLETE:
        return old_slots(c),jread(PILOT/'rotations.json')[c]
    meta=jread(NEW/'representations.json')[c]
    with np.load(SOURCE_CACHE/'signals'/(c+'.npz')) as z:
        signals={k:z[k] for k in ('full','random')}
        assert all(H(a.tobytes())==meta['signals'][k] for k,a in signals.items())
        return signals,meta['geometry']


def angles(frames,details):
    words=np.load(PILOT/'words.npy')
    mapper=FullMap(frames[details['anchors']],words,center=True,gain=details['gain'])
    assert mapper.state_id()==details['mapper']
    def place(z):
        v=mapper.pad(z.astype(float)-mapper.origin)
        return {k:(details['gain']*r).astype('f') for k,r in
                      [('random',v),('full',mirrors(v,mapper.mirrors))]}
    return place


def encode():
    import torch
    deps=[PILOT/'geometry.sha256',NEW/'representations.sha256',ROOT/'docs/song-location.md',F/'encode.py']
    for p in deps[:2]:
        check(p)
    CACHE.mkdir(exist_ok=True)
    model=backend()
    target=F/'shifted.json'
    results=jread(target) if target.exists() else {}
    for c in clips():
        p=CACHE/(c+'.npz')
        if c in results:
            assert hashfile(p)==results[c]['file']
            continue
        s,x=raw(c)
        baseline,geometry=reference(c)
        starts,letters=layout(c)
        # Reproduce each source extraction exactly. Initializing SongMAE changed
        # MKL's thread count during preparation of the prospective recordings.
        threads=1 if c in COMPLETE else 5
        torch.set_num_threads(threads)
        place=angles(x,geometry)
        transformed=place(x)
        torch.set_num_threads(5)
        for k,z in transformed.items():
            np.testing.assert_array_equal(z,baseline[k])
        if c in ('Z1','B01','C22'):
            np.testing.assert_array_equal(x,model.embed_spectrogram(s,layers=(5,))[0])
        shifted=np.ascontiguousarray(np.roll(s,500,axis=1))
        times=[(i+500)%1000 for i in starts]
        for a,b in zip(starts,times,strict=True):
            np.testing.assert_array_equal(s[:,a:a+WIDTH],shifted[:,b:b+WIDTH])
        second=model.embed_spectrogram(shifted,layers=(5,))[0]
        moved=np.concatenate([second[b:b+WIDTH] for b in times])
        torch.set_num_threads(threads)
        reencoded=place(moved)
        torch.set_num_threads(5)
        diagnosis=[]
        for k,base in transformed.items():
            parts=np.concatenate([base[a:a+WIDTH] for a in starts]).astype(float)
            y=reencoded[k].astype(float)
            diagnosis.append(np.sum(unit(y)*unit(parts),axis=1))
        np.testing.assert_allclose(*diagnosis,rtol=1.e-6,atol=1.e-6)
        assert diagnosis[0].max()<1.
        with p.with_suffix('.partial').open('wb') as handle:
            np.savez(handle,**reencoded)
        p.with_suffix('.partial').replace(p)
        results[c]=dict(starts=starts,keys=letters,moved=times,file=hashfile(p),
               original=H(s.tobytes()),reencoded=H(second.tobytes()),rotated=H(shifted.tobytes()),
               angle_min=float(np.min(diagnosis[0])),angle_mean=float(np.mean(diagnosis[0])),
               angle_max=float(np.max(diagnosis[0])))
        save(target,results)
        print(c,len(results),'of 102',round(results[c]['angle_mean'],4))
    assert list(results)==list(clips()) and len(results)==102
    freeze(F/'shifted.sha256',[*deps,target])


if __name__=='__main__':
    encode()
