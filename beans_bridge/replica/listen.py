"""One constant text prompt to retrieve across unrelated encoders. No access to distances or labels."""
from inputs import *
from readout import Orient,PRIMARY

def record(study):
    dest=R/(study+'.jsonl')
    seen={}
    if dest.exists():
        for r in map(json.loads,dest.open()):
            k=tuple(r['key'])
            assert k not in seen and r['top']==CODES[np.argmax(r['logits'])]
            seen[k]=r
    return seen


def prepare():
    check(R/'audit.sha256')
    freeze(R/'inputs.sha256',[Path(__file__),R/'audit.sha256',R/'grade.py',E/'inputs.sha256'])


def verify(study):
    data=record(study)
    if not data:return {}
    verified=set()
    a=vocab()[:4]
    for g,k,m,x in items(study):
        for method,w in slots(transform(x),a):
            key=g,k,m,method
            if key not in data:continue
            assert data[key]['slot_sha']==H(w.tobytes())
            verified.add(key)
    assert verified==set(data)
    assert len({r['input_sha'] for r in data.values()})==1
    return data


def run(study):
    assert study in SOURCES
    check(R/'inputs.sha256')
    old=verify(study)
    old_inputs=verify_baseline() if study=='beans' else {}
    anchors=vocab()[:4]
    total=TRIALS[study]*len(ENCODERS[study])*len(ARMS)
    count=matched=0;dest=R/(study+'.jsonl')
    with Orient() as net,dest.open('a',buffering=1) as f:
        assert net.natural==NATIVE
        np.testing.assert_array_equal(net.embed([net.token(' '+a) for a in PRIMARY]),anchors)
        for g,k,m,x in items(study):
            for method,w in slots(transform(x),anchors):
                key=g,k,m,method;count+=1
                if key in old_inputs:
                    actual=net.inject_slots(w,None)[0]
                    assert H(actual.tobytes())==old_inputs[key][0]
                    matched+=1
                if key in old:continue
                r=net.choose(w,None)
                print(json.dumps(dict(key=key,**r),allow_nan=False,separators=(',',':')),file=f)
                if count%256==0:print(count,'/',total,net.report(),flush=True)
    assert matched==len(old_inputs)
    assert len(verify(study))==count==total
    freeze(R/(study+'.sha256'),[dest,R/'inputs.sha256'])
    print(count,'readouts verified and frozen',matched,'baseline tensors reproduced')


if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    else:run(sys.argv[1])

