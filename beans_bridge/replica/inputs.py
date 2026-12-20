"""Four matching studies, never reading the class dictionary or the key."""
from common import *
import sys
import numpy as np
sys.path.insert(0,str(ROOT/'orient'))
from arrange import Carrier,vocab,audit,E,NATIVE,B,CODES,mix
from run import dataset,subset,independent
from geometry import directions,change,split

R=ROOT/'replica'
SOURCES=['beans','esc']
ENCODERS={'beans':['song','noperch'],'esc':['songmae','dasheng']}
TRIALS={'beans':640,'esc':1600}
CENTERS=['centered','center101','center102']
SPANS=['projected','span101','span102']
ARMS=['raw',*CENTERS,*SPANS,'broken','residual','cycle','rigid','translated','short','unscaled']


def items(study):
    if study=='beans':
        for g,k,_,x in dataset():
            for kind in ENCODERS[study]:
                yield g,k,kind,subset(x,kind)
    else:
        trials=jread(R/'trials.json')
        with np.load(R/'vectors.npz',allow_pickle=False) as z:
            bank={name:z[name] for name in ENCODERS[study]}
        for k,idx in trials.items():
            for kind in ENCODERS[study]:yield 'esc',k,kind,bank[kind][idx]


def transform(x):
    h=independent(x,'centered')
    u=directions(h[:4])
    assert u.shape[0]==3
    p=change(h,'span',u)
    latent,_=split(h[-1].astype(float),u)
    size=float(np.linalg.norm(latent))
    short=h.copy();short[-1]*=size
    unscaled=h.copy();unscaled[-1]=latent
    assert np.allclose(unscaled[:4].astype(float)@unscaled[-1],h[:4].astype(float)@h[-1],atol=1.e-6)
    assert np.isclose(np.linalg.norm(short[-1]),np.linalg.norm(unscaled[-1]),atol=1.e-6)
    return dict(raw=x,centered=h,projected=p,short=short,unscaled=unscaled,residual=change(h,'residual',u))


def slots(v,anchors):
    def scaled(z):return z.astype('f')*(5*NATIVE)
    for k,x in v.items():
        variants=CENTERS if k=='centered' else SPANS if k=='projected' else [k]
        for j,arm in enumerate(variants):
            z=mix(x,1000+10*j)
            yield arm,scaled(z)
            if arm=='projected':
                yield 'cycle',scaled(np.vstack([np.roll(z[:4],1,axis=0),z[-1]]))
                b=z.copy()
                b[-1]=mix(x[-1:],51000)[0]
                yield 'broken',scaled(b)
                frame=Carrier(x[:4],anchors)
                w=frame.place(x)
                yield 'rigid',scaled(w)
                yield 'translated',frame.translate(w)


def verify_baseline():
    check(B/'predictions.sha256')
    original={}
    for line in (B/'predictions.jsonl').open():
        row=json.loads(line)
        g,k,mode,encoder=row['key']
        if encoder in ENCODERS['beans']:
            label='raw' if mode=='independent' else 'centered'
            original[g,k,encoder,label]=(row['vector_sha'],row['signal_sha'])
    assert len(original)==640*4
    return original


def run():
    for path in [R/'trials.sha256',E/'audit.sha256',B/'codes.sha256']:check(path)
    previous=verify_baseline()
    anchors=vocab()[:4]
    errors=Counter()
    measurements={}
    for study in SOURCES:
        n=0
        for g,k,enc,x in items(study):
            v=transform(x)
            if study=='beans':
                for arm in ['raw','centered']:
                    assert H(v[arm].tobytes())==previous[g,k,enc,arm][1]
            h,p=v['centered'],v['projected']
            assert np.array_equal(h[:4],p[:4])
            norm=lambda a:a[:4].astype(float)@a[-1]
            assert norm(h).argmax()==norm(p).argmax()
            for method,err in audit(p,Carrier(h[:4],anchors)).items():
                errors[method]=max(errors[method],err)
            seen=set()
            for arm,a in slots(v,anchors):
                assert a.shape==(5,6656) and a.dtype==np.float32 and np.isfinite(a).all() and arm not in seen
                seen.add(arm)
            assert seen==set(ARMS)
            measurements.setdefault(g,{}).setdefault(k,{})[enc]=dict(
                size=float(np.linalg.norm(v['unscaled'][-1])),
                raw=int(norm(x).argmax()),nearest=int(norm(h).argmax()),
                original_gap=float(np.diff(np.sort(norm(h))[-2:])[0]),
                enlarged_gap=float(np.diff(np.sort(norm(p))[-2:])[0]))
            n+=1
        assert n==TRIALS[study]*2
        print(study,n,'episodes x',len(ARMS),'methods verified')
    print('maximum discrepancies',errors)
    save(R/'audit.json',dict(errors=errors,domains=measurements),True)
    freeze(R/'audit.sha256',[Path(__file__),R/'audit.json',R/'trials.sha256',E/'audit.sha256',B/'codes.sha256',B/'predictions.sha256'])


if __name__=='__main__':run()

