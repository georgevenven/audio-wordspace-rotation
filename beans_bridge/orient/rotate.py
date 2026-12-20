"""A rank-three isometry fixed solely by the four reference recordings and four unrelated words."""
import hashlib
import numpy as np


def token(word):
    return hashlib.sha256(word.tobytes()).digest()


def random_rotation(key):
    rng=np.random.default_rng(int.from_bytes(key[:8],'little'))
    q,r=np.linalg.qr(rng.normal(size=(3,3)))
    return q*np.sign(np.diag(r))


def basis(x):
    _,s,v=np.linalg.svd(x,full_matrices=False)
    assert s[2]>1.e-6*s[0] and s[3]<1.e-6*s[0]
    return v[:3]


class Carrier:
    """The full map need not be materialized. Keep two thin orthonormal blocks."""

    def __init__(self,support,words,shift=0):
        identity=[token(a) for a in support]
        assert len(set(identity))==4
        order=sorted(range(4),key=identity.__getitem__)
        # Sort the actual evidence before computing a frame. The SVD signs cannot depend on example order.
        source=support[order].astype(float)
        anchors=np.roll(words.astype(float),shift,axis=0)
        self.origin=anchors.mean(0)
        centered=anchors-self.origin
        self.radius=np.linalg.norm(centered,axis=1).mean()
        left=basis(source)
        right=basis(centered)
        d=(source@left.T).T@(centered@right.T)
        u,s,v=np.linalg.svd(d,full_matrices=False)
        assert min(s)>1.e-6*max(s)
        self.input=left.T@(u@v)
        self.output=right
        assert np.allclose(self.input.T@self.input,np.eye(3),atol=1.e-8)
        assert np.allclose(self.output@self.output.T,np.eye(3),atol=1.e-8)
        self.random=random_rotation(hashlib.sha256(source.tobytes()).digest())

    def place(self,recordings,rotate=False,broken=False):
        # The orientation is chosen already. No inner products with individual references appear here.
        y=recordings.astype(float)@self.input
        if rotate:y=y@self.random
        if broken:y[-1]=y[-1]@random_rotation(token(recordings[-1]))
        return y@self.output

    def translate(self,v):
        return (self.origin+self.radius*v).astype('f')


def audit(h,carrier):
    gram=h.astype(float)@h.astype(float).T
    discrepancies={}
    target=gram[-1,:4]
    for m in ['rigid','spun','translated','broken']:
        v=carrier.place(h,rotate=m=='spun',broken=m=='broken')
        if m=='broken':
            assert np.allclose(np.linalg.norm(v,axis=1),1.,atol=2.e-6)
            np.testing.assert_allclose(v[:4],carrier.place(h)[:4],atol=1.e-10)
            continue
        if m=='translated':
            z=carrier.translate(v).astype(float)
            edges=np.linalg.norm(z[:,None]-z,axis=2)/carrier.radius
            actual=np.linalg.norm(h[:,None]-h,axis=2)
            assert np.argmin(edges[4,:4])==target.argmax()
            diff=np.max(abs(edges-actual))
        else:
            y=v.astype('f').astype(float)
            got=y@y.T
            assert got[-1,:4].argmax()==target.argmax()
            diff=np.max(abs(got-gram))
        assert diff<1.e-5
        discrepancies[m]=float(diff)
    return discrepancies

