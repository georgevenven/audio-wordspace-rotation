"""Contrast orientations at a fixed input-slot norm and audit the original input hashes."""
from arrange import *
from play import Compass,relabel
from functools import lru_cache


class Orient(Compass):
    @lru_cache(maxsize=25)
    def placeholders(self,b):
        if b is None:return self.blank('copy',1)
        ids,loc,keys,sha=self.grid(b)
        return self.embed(ids),loc,keys,sha

    def inject_slots(self,slots,b):
        h,loc,keys,sha=self.placeholders(b)
        v=h.copy()
        v[loc]=slots
        return v,keys,sha

    def choose(self,slots,b):
        x,keys,sha=self.inject_slots(slots,b)
        z=self.forward(x)[keys].astype(float)
        return dict(top=CODES[z.argmax()],logits=z.tolist(),input_sha=sha,vector_sha=H(x.tobytes()),
                    slot_sha=H(slots.tobytes()),tokens=len(x))


def board_for(k,arm):
    if not arm.startswith('grid'):return None
    return relabel(board(k)) if arm.endswith('_shift') else board(k)


def stored(study):
    current=E/(study+'.jsonl')
    found={}
    if current.exists():
        for r in map(json.loads,current.open()):
            k=tuple(r['key'])
            assert k not in found and r['top']==CODES[np.argmax(r['logits'])]
            found[k]=r
    return found


def validate(study):
    data=stored(study)
    allowed=set()
    props=vocab()
    for g,k,x,primary in experiments(study,props):
        if not any((g,k,a) in data for a in CASES[study]):continue
        for a,slots in package(x,primary,props,study):
            key=g,k,a
            if key not in data:continue
            r=data[key]
            assert r['slot_sha']==H(slots.tobytes())
            assert r['signal_sha']==H(x.tobytes())
            b=board_for(k,a)
            assert (list(b) if b else None)==r['board']
            allowed.add(key)
    assert set(data)==allowed
    return data


def baseline(study):
    check(Z/(study+'.sha256'))
    result={}
    for r in map(json.loads,(Z/(study+'.jsonl')).open()):
        g,k,a=r['key']
        if a in ['s100','map','remap']:
            result[g,k,a]=r['vector_sha']
    return result


def prepare():
    check(E/'audit.sha256')
    freeze(E/'inputs.sha256',[E/'audit.sha256',E/'readout.py',E/'grade.py',ROOT/'bridge/vectors.py',
                        ROOT/'compass/play.py',ROOT/'induction/carrier.py'])


def run(study):
    check(E/'inputs.sha256')
    expected=baseline(study)
    old=validate(study)
    out=E/(study+'.jsonl')
    count=matched=0
    n=(640 if study=='beans' else 1639)*len(CASES[study])
    props=vocab()
    with Orient() as lang,out.open('a',buffering=1) as dst:
        assert lang.natural==NATIVE
        np.testing.assert_array_equal(lang.embed([lang.token(' '+w) for w in PRIMARY+SECOND]),props)
        for g,k,x,primary in experiments(study,props):
            v=mix(x,1000)*(5*NATIVE)
            for original in (['s100'] if study=='beans' else ['s100','map','remap']):
                b=None if original=='s100' else board(k) if original=='map' else relabel(board(k))
                orig=lang.inject_slots(v,b)[0]
                assert H(orig.tobytes())==expected[g,k,original]
                matched+=1
            for arm,h in package(x,primary,props,study):
                count+=1
                key=g,k,arm
                if key in old:continue
                b=board_for(k,arm)
                record=lang.choose(h,b)
                row=dict(key=key,board=b,signal_sha=H(x.tobytes()),**record)
                print(json.dumps(row,separators=(',',':'),allow_nan=False),file=dst)
                if count%256==0:print(count,'/',n,lang.report(),flush=True)
    assert matched==len(expected)
    assert len(validate(study))==count==n
    freeze(E/(study+'.sha256'),[out,E/'inputs.sha256',Z/(study+'.sha256')])
    print(count,'inputs frozen, original tensors matched',matched)


if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    else:run(sys.argv[1])

