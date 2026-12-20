"""Streaming nearest-token checks on exactly the inputs used for the 102 songs."""
from functools import lru_cache
import hashlib
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits
from common import ROOT, H, check, jread, save, freeze, hashfile

sys.path.insert(0, str(ROOT/'new_songs'))
from questions import PILOT, SLOTS, F as NEW, Vocabulary, gguf, MODEL, dataset
from extract import FRAME, COMPLETE
from select_audio import load
from rotation import WORDS, CACHE as ORIGINAL
from represent import means

F = ROOT/'song_vocabulary'
CACHE = ROOT/'cache/song_vocabulary'
ROWS = 202048
WIDTH = 6656
CHUNK = 4096
N_THREADS = 5
FIRST = ROOT/'song_groups'
ARMS = ('full','random')


def row_digest(x):
    return H(np.asarray(x, dtype='<f8').tobytes())


def norm64(x):
    return np.sqrt(np.einsum('ij,ij->i', x, x, dtype='f8'))


def basis(word_rows):
    words = word_rows.astype(float)
    w = (words - words.mean(0))[:-1].T
    q, r = np.linalg.qr(w)
    assert np.min(abs(r.diagonal())) > .001
    return q


@lru_cache(None)
def metadata():
    return (jread(PILOT/'rotations.json'), jread(FIRST/'design.json')['clips'],
            jread(NEW/'representations.json'))


def clips():
    return [*COMPLETE, *dataset()]


def signals(c):
    original, times, current = metadata()
    if c in COMPLETE:
        with np.load(FRAME) as file:
            z = file[c]
        path = ORIGINAL/(c+'.npz')
        geo = original[c]
        expected = geo['slots']
        windows = times[c]['bounds']
    else:
        z = load(c)
        path = SLOTS/(c+'.npz')
        geo = current[c]['geometry']
        expected = current[c]['signals']
        windows = current[c]['timing']['energy']
    with np.load(path) as f:
        loaded = {arm:f[arm] for arm in ARMS}
    for k,v in loaded.items():
        assert H(v.tobytes()) == expected[k]
    x = z.astype(float)
    selected = sorted(geo['anchors'], key=lambda j:row_digest(x[j]))
    x -= x[selected].mean(0)
    data = {}
    for k,v in loaded.items():
        average = means(v, windows)
        if c not in COMPLETE:
            name = 'primary' if k == 'full' else 'control'
            assert H(average.tobytes()) == expected[name]
        data[k] = np.vstack([v, average])
    return x, geo['gain'], selected, windows, data


def angles(x):
    a = x @ x.T
    n = np.sqrt(a.diagonal())
    d = np.sqrt(np.maximum(n[:,None]**2+n[None,:]**2 - 2*a, 0))
    np.fill_diagonal(d, 0.)
    cosine = a / (n[:,None]*n[None,:])
    return n,d,cosine


def geometry(x,gain,data):
    norm, dist, cos = angles(x)
    out = {}
    for k,z in data.items():
        n, d, s = angles(z[:1000].astype(float)/gain)
        out[k] = dict(cosine=float(abs(cos-s).max()),
                      distance=float(abs(dist-d).max()/np.median(norm)),
                      length=float(abs(norm-n).max()/np.median(norm)))
        assert max(out[k].values()) < 1.e-6
    return out


def vocab():
    with Vocabulary() as v:
        bank = np.array([v.token(' '+w) for w in WORDS], dtype=int)
    file = gguf.GGUFReader(str(ROOT/'models'/MODEL))
    table = next(t for t in file.tensors if t.name=='token_embd.weight')
    assert len(table.data) == ROWS
    base = np.empty((ROWS,WIDTH), dtype='f')
    norms = np.empty(ROWS, float)
    for i in range(0,ROWS,512):
        rows = slice(i,i+512)
        a = gguf.dequantize(table.data[rows], table.tensor_type)
        n = norm64(a)
        norms[rows] = n
        base[rows] = a / np.where(n>0,n,1)[:,None]
    assert np.isfinite(base).all()
    words = np.load(PILOT/'words.npy')
    assert np.all(norms[bank]>0)
    np.testing.assert_allclose(base[bank],words/norm64(words)[:,None],atol=1.e-7)
    return base,norms,bank,basis(words)


def nearest(y,base,norms,bank,q):
    n = norm64(y)
    u = (y/n[:,None]).astype('f')
    squared = np.sum((u.astype(float)@q)**2, axis=1)
    ids = np.arange(len(y))
    scores = u@base[bank].T
    within = scores.argmax(1)
    word_score = scores[ids,within]
    best = np.full(len(y),-np.inf,'f')
    second = best.copy()
    token = np.zeros(len(y),int)
    rank = np.ones(len(y),int)
    for i in range(0,ROWS,CHUNK):
        upper = min(i+CHUNK,ROWS)
        raw = u@base[i:upper].T
        raw[:, norms[i:upper]==0] = -np.inf
        j = raw.argmax(1)
        block = raw[ids,j]
        improve = block>best
        token[improve] = i+j[improve]
        second = np.maximum(second, np.minimum(best,block))
        best = np.maximum(best,block)
        raw[:,bank[(bank>=i)&(bank<upper)]-i] = -np.inf
        rank += (raw>word_score[:,None]).sum(1)
        raw[ids,j] = -np.inf
        # Also consider each member of the 24-word bank, temporarily removed above.
        second = np.maximum(second,raw.max(1))
    # If a word-bank member is the runner up it must be in the two highest scoring names.
    scores[ids,within] = -np.inf
    other_name = scores.max(1)
    second = np.maximum(second,np.where(np.isin(token,bank),other_name,word_score))
    assert (best >= second-3e-6).all() and (rank >= 1).all()
    gap = np.maximum(0,best-second)
    ratio = n/norms[token]
    assert np.allclose((u.astype(float) * base[token]).sum(1),best,atol=3.e-6,rtol=0)
    return dict(id=token, cosine=best, gap=gap, word=bank[within], word_cosine=word_score,
                word_rank=rank, span2=squared, ratio=ratio)


def check_subset(c, result, data, base, norms, bank):
    # A fresh exhaustive float64 dot product for selected rows independent of the block maxima.
    index = [int(H('inspect-word-'+c)[:12],16) % 1000,
             1000+int(H('inspect-mean-'+c)[:12],16) % (len(data)-1000)]
    y = data[index].astype(float)
    y /= norm64(y)[:,None]
    scores = np.empty((len(y),len(base)),float)
    for i in range(0,len(base),CHUNK):
        r = slice(i,i+CHUNK)
        scores[:,r] = y@base[r].astype(float).T
    scores[:,norms==0] = -np.inf
    best = scores.max(1)
    top = scores[np.arange(len(y)),result['id'][index]]
    assert np.max(best-top) < 3.e-6
    np.testing.assert_allclose(best, result['cosine'][index], atol=3.e-6)
    gap = best-np.partition(scores,-2,axis=1)[:,-2]
    np.testing.assert_allclose(gap,result['gap'][index],atol=3.e-6)
    return dict(rows=index, unambiguous=int(sum(gap>3.e-6)),
                agreement=int(sum(scores.argmax(1)==result['id'][index])),
                max_score_error=float(max(abs(top-result['cosine'][index]))))


def run():
    deps = [PILOT/'geometry.sha256', FIRST/'inputs.sha256', NEW/'representations.sha256',
            F/'scan.py', ROOT/'docs/song-vocabulary.md']
    for p in deps[:3]:
        check(p)
    freeze(F/'design.sha256',deps)
    CACHE.mkdir(exist_ok=True,parents=True)
    t = time.time()
    base, norms, bank, q = vocab()
    print('native rows',len(norms),'positive',int((norms>0).sum()),'seconds',round(time.time()-t,1))
    status = F/'measurements.json'
    results = jread(status) if status.exists() else {}
    for c in clips():
        file = F/(c+'.npz')
        if c in results:
            assert hashfile(file) == results[c]['sha']
            continue
        x, gain, selected, windows, data = signals(c)
        pairing = geometry(x,gain,data)
        combined = np.concatenate(list(data.values()))
        values = nearest(combined,base,norms,bank,q)
        arrays = {}
        checks = {}
        for arm,m in zip(ARMS,np.split(np.arange(len(combined)),2),strict=True):
            records = {k:v[m] for k,v in values.items()}
            checks[arm] = check_subset(c,records,data[arm],base,norms,bank)
            records['target'] = np.full(len(m),-1)
            records['target'][selected] = bank
            records['target_cosine'] = np.full(len(m),-1.,float)
            v = data[arm][selected]
            records['target_cosine'][selected] = np.sum(v.astype(float)*base[bank],axis=1)/norm64(v)
            arrays.update({arm+'_'+k:row for k,row in records.items()})
        tmp = file.with_suffix('.partial')
        with tmp.open('wb') as out:
            np.savez_compressed(out,**arrays)
        tmp.replace(file)
        results[c] = dict(sha=hashfile(file), words=bank.tolist(), assigned=selected,
                          entries=len(windows), vocabulary=int(sum(norms>0)), angles=pairing, checks=checks)
        save(status,results)
        print(c,len(results),len(combined),round(time.time()-t,2),'s')
    assert len(results)==len(clips())==102
    freeze(F/'measurements.sha256',[F/'design.sha256',status,*[F/(c+'.npz') for c in results]])


if __name__ == '__main__':
    with threadpool_limits(limits=N_THREADS):
        run()
