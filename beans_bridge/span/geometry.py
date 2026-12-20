"""Reference-only span and its orthogonal complement. Neither the answer nor the reference order is needed."""
import numpy as np

def length(x):
    return np.linalg.norm(x,axis=-1,keepdims=True)
def directions(reference):
    a=np.asarray(reference,dtype=np.float64)
    _,s,q=np.linalg.svd(a,full_matrices=False)
    return q[s>1.e-6*s[0]]
def split(q,basis):
    # Each row of basis is orthonormal. A projector is applied only to a single clip.
    projected=(q@basis.T)@basis
    return projected,q-projected
def change(x,condition,basis=None):
    if condition=='original':return x
    if basis is None:basis=directions(x[:4])
    a,b=split(x[4].astype(float),basis)
    if condition=='span':v=a
    elif condition=='quarter':v=a+.25*b
    elif condition=='residual':v=b
    else:raise ValueError(condition)
    # A repeated exact reference has no residual. Preserve the zero vector in that control.
    if condition=='residual' and length(v)<2e-6:v=np.zeros_like(v)
    y=x.copy()
    y[4]=v/max(float(np.linalg.norm(v)),1.e-12)
    return y
def inspect(x):
    u=directions(x[:4])
    assert len(u)<=4 and np.max(abs(u@u.T-np.eye(len(u))))<1.e-10
    a,b=split(x[4].astype(float),u)
    overlaps=[]
    for condition in ['original','quarter','span','residual']:
        y=change(x,condition,u)
        assert np.array_equal(x[:4],y[:4]) and np.isfinite(y).all()
        overlaps.append(np.asarray(y[:4],float)@np.asarray(y[4],float))
    full,partial,projected,noise=overlaps
    assert np.allclose(projected*np.linalg.norm(a),full,atol=2.e-6)
    assert np.allclose(partial*np.linalg.norm(a+.25*b),full,atol=2.e-6)
    assert np.max(abs(noise))<2.e-6
    assert full.argmax()==partial.argmax()==projected.argmax()
    gap=lambda z:float(np.diff(np.sort(z)[-2:])[0])
    return dict(rank=len(u),size=float(np.linalg.norm(a)),residue=float(np.linalg.norm(b)),
        nearest=int(full.argmax()),gap=gap(full),quarter=gap(partial),projected=gap(projected),
        max_discrepancy=float(np.max(abs(projected*np.linalg.norm(a)-full))),
        cosine_null=float(np.max(abs(noise))))
