"""Map each human command to one token. The answer key is never loaded."""
from common import *
import sys
sys.path.insert(0,str(ROOT/'compass'))
from play import THINGS,LEX,situation,BOARDS,board,relabel,J,render,gguf,MODEL
from token_check import Vocabulary
from frame import *
G=ROOT/'native'
CARDINAL=['north','east','south','west']
VARIANTS=['primary','reassign','broken']
JOBS=['map','remap','copy','cardinal']


def describe(q,b,word='@'):
    if q in ('map','remap'):
        scene=situation(b if q=='map' else relabel(b),word=4)
        assert scene.endswith(' up')
        return render(scene[:-2]+word,prefix='Object:'),THINGS
    if q=='copy':
        p='Write the given direction again. Answer with one word.\nMove direction: '+word
        return render(p,prefix='Direction:'),LEX
    if q=='cardinal':
        p=('On a standard map with north at the top, which cardinal direction does the move point to? '
           'Answer with one compass direction.\nMove direction: '+word)
        return render(p,prefix='Direction:'),CARDINAL
    raise ValueError(q)


def prompt(vocab,q,b):
    raw,labels=describe(q,b)
    ids=vocab.toks(raw)
    loc,=np.flatnonzero(ids==vocab.token(' @'))
    codes=[vocab.token(' '+w) for w in labels]
    for w in LEX:
        v=ids.copy()
        v[loc]=vocab.token(' '+w)
        assert np.array_equal(v,vocab.toks(describe(q,b,w)[0]))
    return ids,int(loc),codes,H(raw)


def native_lexicon(vocab):
    f=gguf.GGUFReader(str(ROOT/'models'/MODEL))
    tensor=next(r for r in f.tensors if r.name=='token_embd.weight')
    rows=[]
    for w in LEX:
        i=vocab.token(' '+w)
        rows.append(gguf.dequantize(tensor.data[i:i+1],tensor.tensor_type)[0])
    return np.stack(rows)


def audit():
    check(J/'vectors.sha256');check(J/'inputs.sha256')
    with Vocabulary() as v:
        for b in BOARDS:
            for q in JOBS:prompt(v,q,b)
        words=native_lexicon(v)
    with np.load(J/'vectors.npz') as f:
        roots=f['dictionary'].astype(float)
        samples=f['samples'].astype(float)
        keys=f['keys']
    assert len(keys)==1639 and np.isfinite(samples).all()
    rng=np.random.default_rng(717231)
    x=samples-roots.mean(0)
    broken=x[:,rng.permutation(x.shape[-1])]*rng.choice([-1.,1.],x.shape[-1])+roots.mean(0)
    # Under reassignment the pronunciation of word i should trigger the word i+1.
    y,c=project(samples,roots,words)
    remapped,d=project(samples,roots,np.roll(words,-1,axis=0))
    randomized,w=project(broken,roots,words)
    assert np.array_equal(c,d)
    a,h,_=tetrahedron(words)
    assert np.array_equal(((remapped-a)@h.T).argmax(1),(c.argmax(1)+1)%4)
    assert np.array_equal(((y-a)@h.T).argmax(1),c.argmax(1))
    # Exact frame invariance under arbitrary shared rotations in the sound coordinate system.
    order=rng.permutation(samples.shape[-1])
    np.testing.assert_array_equal(y,project(samples[:,order],roots[:,order],words)[0])
    vectors=dict(keys=keys,lexicon=words,primary=y,reassign=remapped,broken=randomized,centroid=a.astype('f'),
                 ordinary=(unit(x)@unit(roots-roots.mean(0)).T).argmax(1),polar=c.argmax(1))
    assert all(v.shape==(1639,6656) for k,v in vectors.items() if k in VARIANTS)
    dest=G/'slots.npz'
    if dest.exists():
        with np.load(dest) as f:
            assert set(f.files)==set(vectors)
            for k,v in vectors.items():assert np.array_equal(f[k],v)
    else:np.savez(dest,**vectors)
    save(G/'calculation.json',dict(dictionary=LEX,cardinal=CARDINAL,objects=THINGS,n=len(y),
        average_word_length=float(np.linalg.norm(words,axis=1).mean()),
        typical_slot_length=float(np.median(np.linalg.norm(y,axis=1))),
        paired_mean=float(np.mean(vectors['ordinary']==vectors['polar'])),
        median_retention=float(np.median(np.linalg.norm(c,axis=1)/np.linalg.norm(x,axis=1))),
        agreement_broken=float(np.mean(w.argmax(1)==c.argmax(1)))))
    print(jread(G/'calculation.json'))


if __name__=='__main__':audit()

