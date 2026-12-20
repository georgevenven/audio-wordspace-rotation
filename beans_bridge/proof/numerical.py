"""Measure how MKL versus OpenBLAS affects float32 rounding in the reference projector."""
from replay import read,sha,prepare,np,BASE,FOLDER,MODES,json
import sys


def values():
    with np.load(BASE/'induction/codes.npz') as f:
        bank=dict(zip(f['sources'],f['codes'],strict=True))
    for r in read('questions.csv'):
        x=np.stack([bank[r[k]] for k in 'ABCDQ'])
        versions=prepare(x)[0]
        yield r['item'],versions


def reference():
    path=BASE/'cache/proof-reference.npy'
    if sys.argv[1]=='reference':
        result=np.stack([[a[k][-1] for k in MODES] for _,a in values()])
        np.save(path,result)
        print('Saved',result.shape)
        return
    older=np.load(path,mmap_mode='r')
    bad={}
    worst=0
    entries=0
    for j,(k,variants) in enumerate(values()):
        for m,name in enumerate(MODES):
            a=variants[name][-1]
            recorded=older[j,m]
            ix=np.where(a!=recorded)[0]
            if len(ix):
                e=float(np.max(abs(recorded-a)))
                entries+=len(ix)
                worst=max(worst,e)
                bad[k+'/'+name]=[(int(i),float(recorded[i]),float(a[i])) for i in ix]
    print('Changed query vectors',len(bad),'coefficients',entries,'max error',worst)
    (BASE/'cache/proof-reference.json').write_text(json.dumps(bad))


if __name__=='__main__':reference()
