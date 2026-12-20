"""ICRL-inspired OT-PCA versus reference-subspace projection. No answer keys."""
from pathlib import Path
import sys
import numpy as np
from common import ROOT, H, jread, save, check, freeze
from token_check import Vocabulary
from vectors import gguf, MODEL
sys.path.insert(0,str(ROOT/'induction'))
from carrier import DIM, mix, unit, independent
from span.geometry import change

F=ROOT/'transport'
R=ROOT/'replica'
SEEDS=(100,101,102)
CORE=('ot','ot_center','ot_span','center','span')
EXTRA=('ot_gain','full_ot','full_gain','raw','pad','broken')


def source():
    with np.load(F/'audio.npz') as data:
        x,s=data['states'],data['support']
    trials=jread(R/'trials.json')
    assert len(trials)==1600 and set(np.nonzero(~s)[0])=={a[4] for a in trials.values()}
    assert all(s[ids[:4]].all() and not s[ids[4]] for ids in trials.values())
    return x,s,trials


def target(x):
    from sklearn.decomposition import PCA
    vocab=set()
    with Vocabulary() as tok:
        a=PCA(n_components=20,svd_solver='full').fit_transform(x.astype(float))
        for values in a:
            string='['+', '.join(format(v,'.3g') for v in values)+']'
            vocab.update(map(int,tok.toks(string,False)))
    table=gguf.GGUFReader(str(ROOT/'models'/MODEL))
    tensor=next(t for t in table.tensors if t.name=='token_embd.weight')
    idx=sorted(vocab)
    y=gguf.dequantize(tensor.data[idx],tensor.tensor_type)
    assert y.shape==(len(idx),DIM) and len(idx)>=12
    ids=np.random.default_rng(35188).choice(np.arange(1024,195000),size=1024,replace=False)
    norm=np.median(np.linalg.norm(gguf.dequantize(tensor.data[ids],tensor.tensor_type),axis=1)).item()
    return y,idx,norm


def linear(x,seed):
    rng=np.random.default_rng(1393280+seed)
    a=x
    for width in (64,64,DIM):
        a=a@rng.normal(scale=.02,size=(a.shape[-1],width)).astype('f')
    return a


def match(x,s,y):
    src=x[s].astype(float)
    dst=y.astype(float)
    a,b=src.std(0,ddof=1),dst.std(0,ddof=1)
    assert min(a)>0
    scale=b/a
    shift=dst.mean(0)-src.mean(0)*scale
    out=(x*scale+shift).astype('f')
    probe=out[s].astype(float)
    np.testing.assert_allclose(probe.mean(0),dst.mean(0),atol=1.e-7)
    np.testing.assert_allclose(probe.std(0,ddof=1),b,atol=1.e-7)
    return out


def models(x,s,target_vocab,seed):
    narrow=match(linear(x,seed),s,target_vocab)
    wide=match(mix(x,seed*10),s,target_vocab) if seed==100 else None
    return narrow,wide


def map_batch(x,idx,narrow,wide,norm,seed):
    state=x[idx]
    u=unit(state)
    strength=norm*5
    h=independent(u,'centered')
    z=change(h,'span')
    # The reference projection in prior coordinates uses their own centered cosine.
    a=narrow[idx]
    c=independent(a,'centered')
    yield 'ot',a
    yield 'ot_center',c*strength
    yield 'ot_span',change(c,'span')*strength
    yield 'center',mix(h,seed*10)*strength
    yield 'span',mix(z,seed*10)*strength
    if seed==SEEDS[0]:
        yield 'ot_gain',unit(a)*strength
        yield 'full_ot',wide[idx]
        yield 'full_gain',unit(wide[idx])*strength
        yield 'raw',mix(u,seed*10)*strength
        v=np.pad(u,((0,0),(0,DIM-u.shape[1])))
        yield 'pad',unit(v-v.mean(axis=1,keepdims=True))*norm
        y=mix(z,seed*10)
        y[-1]=mix(z[-1:],seed*10+50000)[0]
        yield 'broken',y*strength


def batches():
    x,s,trials=source()
    with np.load(F/'vocab.npz') as g:
        y=g['words']
        norm=float(g['norm'])
    for seed in SEEDS:
        narrow,wide=models(x,s,y,seed)
        for item,idx in trials.items():
            for arm,h in map_batch(x,idx,narrow,wide,norm,seed):
                yield (item,seed,arm),np.ascontiguousarray(h,dtype='f')


def total():
    return 1600*(len(SEEDS)*len(CORE)+len(EXTRA))


def prepare():
    check(F/'audio.sha256')
    check(ROOT/'induction/selection.sha256')
    cfg=jread(ROOT/'induction/selection.json')['chosen']['1']['options']
    assert cfg==dict(repeats=1,style='copy',space='isometry',gain=5.)
    x,s,trials=source()
    y,ids,norm=target(x[s])
    file=F/'vocab.npz'
    if not file.exists():
        np.savez(file,words=y,ids=ids,norm=norm)
    with np.load(file) as f:
        assert np.array_equal(y,f['words']) and f['ids'].tolist()==ids and f['norm']==norm
    print(len(ids),'PCA string vocabulary items, norm',norm)
    verify={}
    for key,h in batches():
        assert key not in verify and np.isfinite(h).all() and h.shape==(5,DIM)
        item,seed,arm=key
        z=unit(h).astype(float)
        nearest=int((z[:4]@z[4]).argmax())
        if arm in ['ot_span','span']:
            other='ot_center' if arm=='ot_span' else 'center'
            assert nearest==verify[item,seed,other]['nearest']
        if arm=='center':
            orig=independent(unit(x[trials[item]]),'centered').astype(float)
            assert nearest==int((orig[:4]@orig[4]).argmax())
        verify[key]=dict(sha=H(h.tobytes()),nearest=nearest,mean_norm=float(np.linalg.norm(h,axis=1).mean()))
    assert len(verify)==total()
    audit=F/'stats.json'
    content={'/'.join(map(str,k)):v for k,v in verify.items()}
    if audit.exists():
        assert jread(audit)==content
    else:
        save(audit,content,True)
    freeze(F/'transform.sha256',[file,audit,Path(__file__),F/'audio.sha256',ROOT/'induction/selection.sha256',
           ROOT/'docs/transport.md',ROOT/'induction/carrier.py',ROOT/'span/geometry.py',ROOT/'bridge/token_check.py'])
    print('Verified',len(verify),'input tensors and',len(SEEDS)*len(trials)*2,'unchanged decisions')


if __name__=='__main__':
    prepare()
