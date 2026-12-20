"""Use one static human speech vector to answer unrelated prompts, without labels or the dictionary in context."""
from prepare import *
from vectors import Vectors
from functools import lru_cache

SPECIAL=['centroid','literal0','literal1','literal2','literal3']
ROLES={'primary':JOBS,'broken':['map','remap','copy'],'reassign':['map','remap','copy']}


def lock():
    for f in [J/'vectors.sha256',J/'inputs.sha256']:check(f)
    files=[ROOT/'docs/native.md',J/'vectors.sha256',J/'inputs.sha256',ROOT/'bridge/token_check.py',
           ROOT/'tools/vocabulary.cpp',G/'slots.npz',G/'calculation.json']
    freeze(G/'inputs.sha256',files+[G/n for n in ['prepare.py','frame.py','hear.py','grade.py']])


def stream(f):
    for b in BOARDS:
        for q in JOBS:
            if q!='map' and b!=BOARDS[0]:continue
            for arm in SPECIAL:
                slot=f['centroid'] if arm=='centroid' else f['lexicon'][int(arm[-1])]
                yield ('fixed',BOARDS.index(b),arm,q),b,slot
    for i,k in enumerate(f['keys']):
        key=str(k)
        b=board(key)
        for arm,labels in ROLES.items():
            for q in labels:yield ('audio',key,arm,q),b,f[arm][i]


def storage():
    with np.load(G/'slots.npz',allow_pickle=False) as p:
        return {name:p[name] for name in p.files if name not in ['ordinary','polar']}


def log():
    prior={}
    out=G/'predictions.jsonl'
    if out.exists():
        for r in map(json.loads,out.open()):
            key=tuple(r['key'])
            assert key not in prior and r['answer']==np.argmax(r['logits'])
            prior[key]=r
    return prior


def verify(f):
    data=log()
    used=set()
    for key,b,slot in stream(f):
        if key in data:
            r=data[key]
            assert r['slot_sha']==H(slot.tobytes()) and r['board']==list(b)
            assert r['input_sha']==H(describe(key[-1],b)[0])
            used.add(key)
    assert set(data)==used
    return data


class Single(Vectors):
    @lru_cache(maxsize=96)
    def template(self,q,b):
        ids,i,codes,sha=prompt(self,q,b)
        return self.embed(ids),i,codes,sha

    def read(self,slot,q,b):
        h,i,keys,sha=self.template(q,b)
        v=h.copy()
        v[i]=slot
        scores=self.forward(v)[keys].astype(float)
        return dict(answer=int(scores.argmax()),logits=scores.tolist(),input_sha=sha,slot_sha=H(slot.tobytes()),
                    vector_sha=H(v.tobytes()),tokens=len(h))


def run():
    check(G/'inputs.sha256')
    f=storage();seen=verify(f)
    dest=G/'predictions.jsonl'
    total=sum(1 for _ in stream(f))
    with Single() as g,dest.open('a',buffering=1) as out:
        assert np.array_equal(f['lexicon'],g.embed([g.token(' '+w) for w in LEX]))
        for i,(key,b,slot) in enumerate(stream(f),1):
            if key in seen:continue
            r=g.read(slot,key[-1],b)
            print(json.dumps(dict(key=key,board=b,**r),allow_nan=False,separators=(',',':')),file=out)
            if i%256==0:print(i,'/',total,g.report(),flush=True)
    assert len(verify(f))==total
    freeze(G/'predictions.sha256',[dest,G/'inputs.sha256'])
    print('Locked',total,'predictions')


if __name__=='__main__':
    if 'prepare' in sys.argv:
        lock();f=storage()
        print(sum(1 for _ in stream(f)),'forward passes')
    else:run()

