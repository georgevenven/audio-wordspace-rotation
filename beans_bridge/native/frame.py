"""Closed-form partial isometry for matching, centered four-row dictionaries."""
import numpy as np


def unit(v):
    length=np.linalg.norm(v,axis=-1,keepdims=True)
    if np.any(length<1.e-8):raise ValueError('zero-length direction')
    return v/length


def tetrahedron(prototypes):
    assert prototypes.ndim==2 and len(prototypes)==4
    centroid=prototypes.astype(float).mean(0)
    x=prototypes-centroid
    u,s,v=np.linalg.svd(x,full_matrices=False)
    assert s[-1]<1.e-8*s[0] and s[2]>1.e-6*s[0]
    frame=u[:,:3]@v[:3]
    assert np.allclose(frame@frame.T,np.eye(4)-.25,atol=1.e-9)
    radius=float(np.linalg.norm(x,axis=1).mean())
    return centroid,frame,radius


def project(raw,source,target):
    a,f,_=tetrahedron(source)
    b,h,r=tetrahedron(target)
    # Keep native word scale even for a weak projection. A low-norm projection can be unreliable.
    coeff=(raw-a)@f.T
    direction=unit(coeff)
    out=direction@h
    assert np.allclose(out@h.T,direction,atol=1.e-9)
    np.testing.assert_allclose(np.linalg.norm(out,axis=-1),1.,atol=1.e-9)
    return (b+r*out).astype('f'),coeff

