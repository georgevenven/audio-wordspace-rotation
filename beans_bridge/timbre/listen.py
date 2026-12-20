"""Test five continuous inputs, one per recording. The script consumes neither similarities nor keys."""
from frame import *
import sys
sys.path.insert(0,str(ROOT/'orient'))
from readout import Orient,PRIMARY,NATIVE,Carrier,mix,vocab,E,CODES
SEEDS=['s100','s101','s102']
EXTRA=['cycle1','cycle2','cycle3','broken','rigid','translated']


def envelopes():
    # Even the arbitrary orientation of the energy control should depend only on its own features.
    with np.load(F/'views.npz') as z:
        by_file=dict(zip(z['sources'],z[CONTROL],strict=True))
    output={}
    for g,task in SERIES.items():
        for r in jread(D/(task+'.json')):
            z=np.stack([by_file[Path(p).stem] for p in r['paths']])
            order=sorted(range(4),key=lambda j:H(z[j].tobytes()))
            x=normalize(z,order)
            output[g,r['id']]=unit(x@basis(x[order]).T).astype('f')
    return output


def packets():
    words=vocab()[:4]
    control=envelopes()
    for g,k,kind,x in items():
        if kind==CONTROL:
            y=control[g,k]
            np.testing.assert_allclose(x@x.T,y@y.T,atol=1.e-6)
            x=y
        def scale(y):return y.astype('f')*(5*NATIVE)
        for i,arm in enumerate(SEEDS):
            h=scale(mix(x,1000+10*i))
            yield (g,k,kind,arm),h
            if i==0 and kind==KINDS[0]:
                for n in range(1,4):
                    rotated=np.vstack([np.roll(h[:4],n,axis=0),h[-1]])
                    yield (g,k,kind,'cycle'+str(n)),rotated
                b=h.copy()
                b[-1]=scale(mix(x[-1:],51000))[0]
                yield (g,k,kind,'broken'),b
                padded=np.pad(x,((0,0),(0,1)))
                carrier=Carrier(padded[:4],words)
                u=carrier.place(padded)
                yield (g,k,kind,'rigid'),scale(u)
                yield (g,k,kind,'translated'),carrier.translate(u)


def records():
    d={}
    dest=F/'predictions.jsonl'
    if dest.exists():
        for r in map(json.loads,dest.open()):
            k=tuple(r['key'])
            assert k not in d and r['top']==CODES[np.argmax(r['logits'])]
            d[k]=r
    return d


def verify():
    data=records()
    planned=jread(F/'slots.json')
    for key,r in data.items():assert r['slot_sha']==planned['.'.join(key)]
    assert len({v['input_sha'] for v in data.values()})<=1
    return data


def prepare():
    check(F/'geometry.sha256');check(E/'inputs.sha256')
    signatures={}
    for key,h in packets():
        assert h.shape==(5,6656) and np.isfinite(h).all() and h.dtype==np.float32
        signatures['.'.join(key)]=H(h.tobytes())
    assert len(signatures)==640*(len(SEEDS)*len(KINDS)+len(EXTRA))
    save(F/'slots.json',signatures,True)
    freeze(F/'inputs.sha256',[F/'slots.json',F/'geometry.sha256',E/'inputs.sha256',Path(__file__),F/'grade.py'])
    print('locked',len(signatures),'trials')


def run():
    check(F/'inputs.sha256')
    data=verify()
    planned=jread(F/'slots.json')
    with Orient() as net,(F/'predictions.jsonl').open('a',buffering=1) as f:
        assert net.natural==NATIVE
        np.testing.assert_array_equal(net.embed([net.token(' '+a) for a in PRIMARY]),vocab()[:4])
        for i,(key,h) in enumerate(packets(),1):
            if key in data:continue
            assert H(h.tobytes())==planned['.'.join(key)]
            r=net.choose(h,None)
            print(json.dumps(dict(key=key,**r),allow_nan=False,separators=(',',':')),file=f)
            if i%240==0:print(i,'/',len(planned),net.report(),flush=True)
    assert len(verify())==len(planned)
    freeze(F/'predictions.sha256',[F/'predictions.jsonl',F/'inputs.sha256'])
    print('locked',len(planned),'readouts')


if __name__=='__main__':
    if 'prepare' in sys.argv:prepare()
    else:run()
