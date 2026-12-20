"""Define a common 3D space for each set of four examples and verify preservation of all rankings."""
from summarize import *

KINDS=['timbre','noperch','means','envelope']


def normalize(v,indices):
    center=np.mean(v[indices],axis=0,dtype=np.float64)
    return unit(v-center)


def assemble(clip,indices):
    parts=[];plain=[];no_perch=[]
    for name in MODELS:
        layer=normalize(clip[name],indices)
        count=layer.shape[1]
        h=(layer*np.sqrt(np.reshape(WEIGHTS,(4,1))/count)).reshape(5,-1)
        parts.append(h)
        plain.append(layer[:,:,0].reshape(5,-1)/np.sqrt(count))
        if name!='perch':no_perch.append(h)
    for kind,blocks in zip(KINDS,[parts,no_perch,plain,[clip[CONTROL]]],strict=True):
        yield kind,normalize(np.concatenate(blocks,axis=1),indices)


def basis(ref):
    # SVD on four supports only. The sign of each vector is irrelevant for geometry.
    _,s,r=np.linalg.svd(ref,full_matrices=False)
    assert s[2]>1.e-8*s[0] and s[3]<1.e-7*s[0],s
    return r[:3]


def compress(x,indices):
    mat=basis(x[indices])
    reduced=x@mat.T
    sizes=np.linalg.norm(reduced,axis=1)
    np.testing.assert_allclose(sizes[:4],1.,atol=1.e-7)
    assert sizes[4]>1.e-7
    send=unit(reduced).astype('f')
    full=x[:4]@x[-1]
    small=send[:4].astype(float)@send[-1]
    assert np.argmax(full)==np.argmax(small)
    error=float(np.max(abs(small*sizes[4]-full)))
    assert error<1.e-6
    return send,dict(size=float(sizes[4]),nearest=int(full.argmax()),error=error,
           gap=float(np.diff(np.sort(full)[-2:])[0]),spread=float(np.diff(np.sort(small)[-2:])[0]))


def examples():
    with np.load(F/'views.npz') as z:bank={k:z[k] for k in z.files}
    ids={h:i for i,h in enumerate(bank.pop('sources'))}
    for g,name in SERIES.items():
        for r in jread(D/(name+'.json')):
            key=[ids[Path(p).stem] for p in r['paths']]
            assert len(key)==5
            clip={name:x[key] for name,x in bank.items()}
            # Canonicalize by the actual acoustic data. No filename or ID affects the basis.
            order=sorted(range(4),key=lambda j:H(clip['song'][j].tobytes()))
            yield g,r['id'],clip,order


def items():
    with np.load(F/'geometry.npz') as z:
        v=z['vectors']
        for g,k,vectors in zip(z['domain'],z['item'],v,strict=True):
            for kind,x in zip(KINDS,vectors,strict=True):
                yield str(g),str(k),kind,x


def main():
    check(F/'views.sha256')
    data={g:{} for g in SERIES}
    vectors=[];ids=[];domains=[];worst=0
    for g,k,clip,order in examples():
        x={};v=[]
        for kind,vec in assemble(clip,order):
            reduced,info=compress(vec,order)
            x[kind]=info
            v.append(reduced)
            worst=max(worst,info['error'])
        samples=clip['samples']
        dist=np.abs(np.log(samples[:-1]/samples[-1]))
        x['duration_choices']=np.flatnonzero(np.isclose(dist,dist.min(),rtol=0,atol=1.e-12)).tolist()
        data[g][k]=x
        ids.append(k);vectors.append(v);domains.append(g)
        if len(ids)%100==0:print(len(ids),flush=True)
    assert len(set(ids))==len(vectors)==640
    dest=F/'geometry.npz'
    out=dict(domain=domains,item=ids,vectors=vectors)
    if dest.exists():
        with np.load(dest) as z:
            for k,v in out.items():np.testing.assert_array_equal(v,z[k])
    else:np.savez(dest,**out)
    save(F/'audit.json',data,True)
    print(len(ids),'episodes x',len(KINDS),'variants, worst dot product error',worst)
    freeze(F/'geometry.sha256',[Path(__file__),dest,F/'audit.json',F/'views.sha256'])


if __name__=='__main__':main()
