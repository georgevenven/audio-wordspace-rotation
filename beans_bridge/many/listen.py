"""One forward pass per intervention. No access to any grade, class name or reference score."""
from place import *
from scipy.special import logsumexp


def plan():
    verify()
    check(ROOT/'orient/beans.sha256')
    check(ROOT/'survey/release.sha256')
    files=[F/x for x in ['place.py','words.npy','extract.py','design.py','listen.py','audit.py','grade.py']]
    freeze(F/'design.sha256',files+[ROOT/x for x in ['docs/more-keys.md','induction/carrier.py','bridge/vectors.py',
          'bridge/glimmer.py','tools/vectors.cpp','tools/read.cpp','orient/beans.sha256','survey/release.sha256']])


def examples():
    check(F/'input.sha256')
    with np.load(F/'features.npz',allow_pickle=False) as bank:
        lookup=dict(zip(bank['ids'],bank['x'],strict=True))
    refs=np.load(F/'words.npy',allow_pickle=False)
    targets={n:Target(refs[:n]) for n in LENGTHS}
    for k,ids in jread(F/'input.json').items():
        n=len(ids)-1
        assert n in LENGTHS and len(set(ids))==n+1
        x=np.stack([lookup[v] for v in ids])
        yield k,n,build(x,targets[n])


class Many(Reader):
    @lru_cache(maxsize=3)
    def base(self,n):
        tokens,pos,index,h=make(self,n)
        return self.embed(tokens),pos,index,h

    def observe(self,v):
        n=len(v)-1
        h,pos,index,tag=self.base(n)
        full=h.copy()
        full[pos]=v
        z=self.forward(full).astype('d')
        choice=z[index]
        winner=int(np.argmax(z))
        return dict(template=tag,input=H(full.tobytes()),slots=H(v.tobytes()),tokens=len(full),
                    mass=float(np.exp(logsumexp(choice)-logsumexp(z))),logits=choice.tolist(),
                    first_token=winner,free=index.index(winner) if winner in index else -1)


def stored():
    data={}
    path=F/'readings.jsonl'
    if path.exists():
        for r in map(json.loads,path.open()):
            k=r['trial']
            assert k not in data and (r['missing'] or list(r['arms'])==ARMS)
            data[k]=r
    return data


def run():
    check(F/'audit.sha256')
    done=stored()
    count=len(jread(F/'input.json'))
    with Many() as model,(F/'readings.jsonl').open('a',buffering=1) as fp:
        np.testing.assert_array_equal(np.load(F/'words.npy'),model.embed([model.token(' '+w) for w in WORDS]))
        assert model.natural==NATIVE
        for i,(k,n,record) in enumerate(examples(),1):
            if k in done:
                old=done.pop(k)
                assert old['missing']==(record is None) and old['n']==n
                if record:
                    assert all(H(record[0][a].tobytes())==old['arms'][a]['slots'] for a in ARMS)
                continue
            row=dict(trial=k,n=n,missing=record is None)
            if record:row['arms']={a:model.observe(record[0][a]) for a in ARMS}
            print(json.dumps(row,allow_nan=False,separators=(',',':')),file=fp)
            if i%64==0 or i==count:print(i,'/',count,model.report())
    assert not done and len(stored())==count
    freeze(F/'output.sha256',[F/'input.sha256',F/'readings.jsonl',F/'audit.sha256'])


if __name__=='__main__':
    if 'plan' in sys.argv:plan()
    else:run()
