"""Check nearest ordering without reading the episode labels. No model choice consumes this file."""
from listen import examples
from place import *


def main():
    keys=np.load(F/'words.npy')
    radii={n:Target(keys[:n]).radius for n in LENGTHS}
    records={}
    errors=Counter()
    counts=Counter()
    changes=Counter()
    for k,n,out in examples():
        r=dict(n=n)
        records[k]=r
        if out is None:
            r.update(missing=True)
            continue
        views,c,y,length=out
        d=y.astype('d')
        gram=d@d.T
        scores=c[:-1].astype('d')@c[-1].astype('d')
        nearest=int(np.argmax(scores))
        assert nearest==np.argmax(gram[-1,:-1])
        gap=float(np.diff(np.sort(scores)[-2:])[0])
        remaining=np.max(np.abs(gram[-1,:-1]*length-scores))
        assert remaining<2.e-6
        errors['restored']=max(errors['restored'],float(remaining))
        for name in ('random','rigid','spun'):
            v=views[name].astype('d')/GAIN
            g=v@v.T
            error=np.max(np.abs(g-gram))
            errors[name]=max(errors[name],float(error))
            assert error<3.e-6 and nearest==np.argmax(g[-1,:-1])
            if not np.array_equal(np.argsort(scores),np.argsort(g[-1,:-1])):changes[name]+=1
        t=views['translated'].astype('d')
        assert nearest==np.argmin(np.linalg.norm(t[:-1]-t[-1],axis=1))
        dist=np.linalg.norm(t[:,None]-t,axis=2)/radii[n]
        error=np.max(abs(dist-np.linalg.norm(d[:,None]-d,axis=2)))
        errors['translated']=max(errors['translated'],float(error))
        assert error<3.e-6
        np.testing.assert_array_equal(views['broken'][:-1],views['rigid'][:-1])
        r.update(missing=False,nearest=nearest,norm=length,gap=gap,
                 signals={name:H(v.tobytes()) for name,v in views.items()})
        counts[n]+=1
        if len(records)%300==0:print('Checked',len(records),'trials')
    save(F/'audit.json',dict(rows=records,maxima=errors,reordered=changes),True)
    print('Widths',dict(counts),'missing',len(records)-sum(counts.values()),'largest discrepancy',dict(errors),
             'changes below the best match',dict(changes))
    freeze(F/'audit.sha256',[F/'input.sha256',F/'audit.json',Path(__file__)])


if __name__=='__main__':main()
