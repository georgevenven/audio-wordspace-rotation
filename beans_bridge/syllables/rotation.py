"""Fit an affine isometry to 24 anonymous frames. Apply it to all 1,000, independently."""
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.fft import idct

from common import ROOT,H,check,freeze,save,jread
from extract import F,FRAME,COMPLETE
from vectors import gguf,MODEL
from token_check import Vocabulary
sys.path.insert(0,str(ROOT/'isometry'))
from linear import FullMap,unit

WORDS = 'lake salt rope tank pen wood soap moon road tree drum star foot ring page shop stone card glass boat wall desk snow gate'.split()
CONTROLS = ['full','bare','random','permuted','delayed','projected','native']
BASES = ['full','random','projected','native']
CACHE = ROOT/'cache/syllables'
GAIN = 5*5.131447792053223
LAG = 280


def get_words():
    file = gguf.GGUFReader(str(ROOT/'models'/MODEL))
    tensor = next(t for t in file.tensors if t.name=='token_embd.weight')
    with Vocabulary() as v:
        ids = [v.token(' '+w) for w in WORDS]
        assert len(set(ids))==len(WORDS)==24
    values = np.stack([gguf.dequantize(tensor.data[i:i+1],tensor.tensor_type)[0] for i in ids])
    np.testing.assert_array_equal(values[:16],np.load(ROOT/'many/words.npy'))
    return values


def samples(frames,count=24):
    x = frames.astype(float)
    v = unit(x-x.mean(0))
    stability = np.zeros(len(x))
    for lag in (1,2):
        sim = np.sum(v[lag:]*v[:-lag],axis=1)
        stability[lag:]+=sim
        stability[:-lag]+=sim
    totals = np.full(len(x),4)
    totals[:2],totals[-2:] = [2,3],[3,2]
    smooth = stability/totals
    ok = smooth>=np.quantile(smooth,.25)
    i = int(np.argmax(np.where(ok,v@v.mean(0),-np.inf)))
    nearest = np.full(len(v),-1.)
    chosen=[]
    for j in range(count):
        chosen.append(i)
        ok[i] = False
        nearest = np.maximum(nearest,v@v[i])
        i = int(np.argmin(np.where(ok,nearest,np.inf)))
    assert len(set(chosen))==count
    return np.asarray(chosen)


def mirrors(padded,axes):
    """Equivalent to applying the reflections in sequence, using one small triangular solve."""
    a = np.tril(2*(axes@axes.T),k=-1)+np.eye(len(axes))
    w = solve_triangular(a,2*(axes@padded.T),lower=True)
    return padded-w.T@axes


def shuffle(clip):
    key = int(H('syllables-order-v1/'+str(clip))[:16],16)
    return np.random.default_rng(key).permutation(1000)


def at(bases,arm,clip):
    if arm=='bare':
        return bases['full']
    if arm=='delayed':
        return np.roll(bases['full'],LAG,axis=0)
    if arm=='permuted':
        return bases['full'][shuffle(clip)]
    return bases[arm]


def load(clip):
    with np.load(CACHE/(str(clip)+'.npz')) as z:
        return {k:z[k] for k in BASES}


def make(x,words,verify=True):
    selected = samples(x,len(words))
    mapper = FullMap(x[selected],words,center=True)
    assert len(mapper.native_axes)==len(words)-1
    centered = x.astype(float)-mapper.origin
    norm = np.linalg.norm(centered,axis=1)
    mapper.gain = GAIN/float(np.median(norm))
    padded = mapper.pad(centered)
    slots = {'random':(mapper.gain*padded).astype('f'),
             'full':(mapper.gain*mirrors(padded,mapper.mirrors)).astype('f')}
    low = centered@mapper.acoustic_axes.T
    reduced = unit(low)@mapper.native_axes
    origin = np.mean(words,axis=0,dtype=float)
    radius = float(np.mean(np.linalg.norm(words-origin,axis=1)))
    slots['projected'] = (reduced*GAIN).astype('f')
    slots['native'] = (origin+radius*reduced).astype('f')
    details = dict(anchors=selected.tolist(),gain=mapper.gain,mapper=mapper.state_id(),rank=len(mapper.native_axes),
                   fraction=float(np.mean(np.linalg.norm(low,axis=1)/norm)))
    if verify:
        # A different order and individual reference implementation of each reflection.
        rng = np.random.default_rng(82734)
        small = rng.permutation(1000)[:33]
        independent = mapper(x[small],oriented=True)
        np.testing.assert_allclose(slots['full'][small],independent,atol=1.e-6,rtol=1.e-6)
        reverse = mirrors(slots['full'].astype(float)/mapper.gain,mapper.mirrors[::-1])
        back = idct(reverse,axis=-1,norm='ortho')[:,mapper.where]*mapper.sign+mapper.origin
        details['max_recovery'] = float(np.max(np.abs(back-x)))
        details['mean_recovery'] = float(np.mean(np.abs(back-x)))
        assert details['max_recovery'] < 5.e-5
        left,right = rng.integers(0,len(x),size=(2,240))
        i = np.r_[np.arange(999),left]
        j = np.r_[np.arange(1,1000),right]
        distance = np.linalg.norm(centered[i]-centered[j],axis=1)
        cosine = (unit(centered[i])*unit(centered[j])).sum(1)
        for tag in ('full','random'):
            placed = slots[tag].astype(float)/mapper.gain
            after = np.linalg.norm(placed[i]-placed[j],axis=1)
            angle = (unit(placed[i])*unit(placed[j])).sum(1)
            err = float(np.max(np.abs(after-distance))/np.median(norm))
            ang = float(np.max(np.abs(angle-cosine)))
            assert max(err,ang)<1.e-6
            details[tag]=dict(pairs=len(i),max_distance_relative_to_median=err,max_cosine=ang)
    return slots,details


def main():
    check(F/'source.sha256')
    words = get_words()
    CACHE.mkdir(exist_ok=True)
    target = F/'words.npy'
    if target.exists():
        np.testing.assert_array_equal(words,np.load(target))
    else:
        np.save(target,words)
    records = {}
    with np.load(FRAME) as z:
        for c in COMPLETE:
            tensors,report = make(z[c],words)
            for v in tensors.values():
                assert v.dtype==np.float32 and v.shape==(1000,6656) and np.isfinite(v).all()
            digests = {t:H(at(tensors,t,c).tobytes()) for t in CONTROLS}
            assert len(set(digests.values()))==6
            report.update(slots=digests)
            records[c] = report
            dest = CACHE/(c+'.npz')
            if not dest.exists():
                np.savez(dest,**tensors)
            for a,v in load(c).items():
                assert H(v.tobytes())==digests[a]
            print(c,'rank',report['rank'],'anchor fraction',round(report['fraction'],3),
                  'max error',report['max_recovery'])
    p = F/'rotations.json'
    if p.exists():
        assert jread(p)==records
    else:
        save(p,records)
    freeze(F/'geometry.sha256',[F/'source.sha256',F/'rotation.py',p,target,ROOT/'docs/syllables.md',
          ROOT/'isometry/linear.py',ROOT/'many/words.npy'])


if __name__=='__main__':
    main()
