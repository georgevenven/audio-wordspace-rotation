"""Project per-encoder similarity, never a letter label, into the word embedding space."""
from relative import *
from vectors import Vectors,render,soft
GRADES=[' terrible',' poor',' fair',' good',' excellent']
KNOTS=np.array([-1.5,-.4,.35,1.15,2.5])
LETTERS='ABCD'
def mixture(x):
    flat=np.asarray(x).reshape(-1)
    eye=np.eye(len(KNOTS))
    return np.stack([np.interp(flat,KNOTS,row) for row in eye],axis=1)
def instruction(name,ask):
    n=DETECT.get(name,4)
    pre=('Five audio encoders compared a query sound to each reference sound. Each row shows their five assessments of the acoustic match. '
         'The scale runs from terrible to poor to fair to good to excellent. Consider how strongly and consistently each reference matches.')
    body='\n'.join(c+' |'+' @'*5 for c in LETTERS[:n])
    if name in DETECT:
        assert 0<=ask<n
        q=(f'Is sound {LETTERS[ask]} present? Some recordings contain none of the examples. Multiple matches are possible. '
           'Look for positive evidence from several encoders. A row of only fair or worse ratings is not sufficient. Answer Yes or No.')
        symbols=['Yes','No']
    else:
        assert ask==-1
        label='species' if name=='unseen' else 'call type'
        q='Exactly one '+label+' matches. Which reference best matches the query? Answer with one letter.'
        symbols=list(LETTERS)
    return pre+'\n'+body+'\n'+q,symbols
def make_inputs():
    sources=['docs/sequence.md','sequence/features.py','sequence/relative.py','sequence/ratings.py',
        'common.py','tier4/aves.py','tier4/songstates.py','bridge/song.py','bridge/perch.py','bridge/vectors.py','bridge/glimmer.py',
        'tools/vectors.cpp','tools/read.cpp','sources/model.json','sources/llama_sha.txt','sources/chat_template.jinja']
    for k,t in TASKS.items():
        sources.extend(['sequence/'+k+'-distances.json','data/'+t+'.json'])
    freeze(EXTRA/'inputs.sha256',[ROOT/k for k in sources])
def tasks(name):
    n=DETECT.get(name,4)
    rows=jread(EXTRA/(name+'-distances.json'))
    for k,r in rows.items():
        for j in range(n):
            x=np.roll(r['scale'],j,axis=0)
            assert x.shape==(n,5)
            weights=mixture(x)
            for ask in (range(n) if name in DETECT else [-1]):
                yield (k,j,ask),weights,*instruction(name,ask)
def current(path):
    out={}
    if path.exists():
        for r in map(json.loads,path.read_text().splitlines()):
            k=(r['key'],r['rotation'],r['ask'])
            assert k not in out and r['top']==r['symbols'][np.argmax(r['logits'])]
            out[k]=r
    return out
def answer_path(name):return EXTRA/(name+'-answers.jsonl')
def verify(name):
    check(EXTRA/'inputs.sha256')
    items=current(answer_path(name))
    count=0
    for k,w,q,s in tasks(name):
        m=items[k]
        assert m['weights_sha']==H(w.astype('f').tobytes()) and m['input_sha']==H(render(q)) and m['symbols']==s
        count+=1
    assert len(items)==count
    return items
def run(g,name):
    dst=answer_path(name)
    old=current(dst)
    with dst.open('a',buffering=1) as f:
        for i,((k,j,ask),w,q,s) in enumerate(tasks(name),1):
            if (k,j,ask) in old:continue
            pred=g.answer(q,GRADES,w,letters=s,normalize=False)
            r=dict(key=k,rotation=j,ask=ask,weights_sha=H(w.astype('f').tobytes()),**pred)
            print(json.dumps(r,separators=(',',':'),allow_nan=False),file=f)
            if i==1 or i%200==0:print(name,i,g.report(),flush=True)
    verified=verify(name)
    freeze(dst.with_suffix('.sha256'),[dst,EXTRA/'inputs.sha256'])
    print(name,len(verified),'validated',flush=True)
if __name__=='__main__':
    make_inputs()
    if 'prepare' not in sys.argv:
        with Vectors() as model:
            for t in sys.argv[1:] or TASKS:run(model,t)

