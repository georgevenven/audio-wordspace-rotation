"""Seven frozen vectors, independent of the three requests. No ordinary sound names."""
from encode import *
from vectors import Vectors
import sys
WORDS=[' apple',' tiger',' truck',' piano']
ALT=[' lemon',' horse',' bus',' guitar']
ASK={
    'second':'Which category does the second word belong to?',
    'single':'Which category appears exactly once?',
    'first_repeat':'Reading left to right, which category is the first to reach two occurrences? Stop at the first repeat.'}
MODES=['soft','reverse','rebind','synonyms','hard','songmae','dasheng','neutral']
def prompt(which):
    return ('Seven concrete nouns follow. Each word denotes a fruit, an animal, a vehicle or a musical instrument. '
            'Three categories occur twice and one occurs once. Some words may be unclear.\n'
            'Sequence: @ @ @ @ @ @ @\n'+ASK[which]+'\nA) fruit\nB) animal\nC) vehicle\nD) musical instrument\nAnswer with just the letter.')
def frame(r,mode):
    assert mode in MODES+['ideal']
    val=np.array(r[mode if mode in VIEWS else 'soft'])
    if mode=='reverse':val=val[::-1]
    if mode=='rebind':val=np.roll(val,1,axis=1)
    if mode=='hard':val=np.eye(4)[val.argmax(1)]
    if mode=='neutral':val=np.full_like(val,.25)
    return ALT if mode=='synonyms' else WORDS,val
def setup():
    files=['docs/lexicon.md','lexicon/encode.py','lexicon/bind.py','lexicon/cases.json','lexicon/evidence.json',
           'lexicon/origin.json','bridge/vectors.py','bridge/glimmer.py','sources/chat_template.jinja','sources/llama_sha.txt',
           'sources/model.json','common.py','tools/read.cpp','tools/vectors.cpp']
    freeze(EXP/'inputs.sha256',[ROOT/k for k in files])
def read_rows(p):
    if not p.exists():return {}
    out={}
    for l in p.read_text().splitlines():
        r=json.loads(l)
        k=(r['episode'],r['mode'],r['which'])
        assert k not in out
        assert r['top']=='ABCD'[np.argmax(r['logits'])]
        out[k]=r
    return out

def run(g,ceiling):
    check(EXP/'inputs.sha256')
    dest=EXP/('ideal.jsonl' if ceiling else 'predictions.jsonl')
    processed=read_rows(dest)
    if ceiling:
        check(EXP/'predictions.sha256')
        check(EXP/'design.sha256')
        data={k:dict(soft=np.eye(4)[v['labels']]) for k,v in jread(EXP/'key.json').items()}
    else:data=jread(EXP/'evidence.json')
    tasks=[(k,mode,what) for k in data for mode in (['ideal'] if ceiling else MODES) for what in ASK]
    assert set(processed)<=set(tasks)
    with dest.open('a',buffering=1) as out:
        for i,(k,mode,what) in enumerate(tasks,1):
            if (k,mode,what) in processed:continue
            anchors,p=frame(data[k],mode)
            pred=g.answer(prompt(what),anchors,p,normalize=False)
            pred.update(episode=k,mode=mode,which=what,evidence_sha=H(np.ascontiguousarray(p,dtype='f').tobytes()))
            print(json.dumps(pred,separators=(',',':'),allow_nan=False),file=out)
            if i%250==0 or i==len(tasks) or i==1:print(i,'/',len(tasks),g.report(),flush=True)
    recs=read_rows(dest)
    assert set(recs)==set(tasks)
    assert len({v['input_sha'] for v in recs.values()})==len(ASK)
    if not ceiling:
        assert len({v['vector_sha'] for v in recs.values() if v['mode']=='neutral'})==len(ASK)
    freeze(dest.with_suffix('.sha256'),[EXP/'inputs.sha256',dest]+([EXP/'design.sha256'] if ceiling else []))
if __name__=='__main__':
    if 'prepare' in sys.argv:setup()
    else:
        with Vectors() as g:
            run(g,False)
            run(g,True)
