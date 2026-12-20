"""One in-context readout for the five headline tasks. Only soft vectors vary within a fixed question type."""
from relations import *
from vectors import Vectors
LETTERS='ABCD'
VARIANTS=['soft','hard','rotated']
def instruction(name,asked=-1):
    detection=name in DETECT
    n=DETECT.get(name,4)
    intro=('Several reference sounds are available. Each letter identifies a distinct reference sound. '
           'Four independent audio encoders each give eight observations about the same query. '
           'Within each row the first four are whole-call comparisons and the last four track local matches in time. '
           'Repeated letters and agreement across rows support a match. Some comparisons may be ambiguous.')
    if detection:
        intro+=(' N means background or no match. Multiple sounds can occur, and sometimes none occur. '
                'A clear secondary match can also be present. Judge each sound independently.')
        assert 0<=asked<n
        end=f"Is reference sound {LETTERS[asked]} present in the query? Answer Yes or No."
        answers=['Yes','No']
    else:
        question='Which species best matches the following recording?' if name=='unseen' else 'Which call type best matches the following recording?'
        end=question+' Respond with the single best letter A, B, C or D.'
        answers=list(LETTERS)
    body='\n'.join(f'Encoder {i+1} |'+' @'*8 for i in range(4))
    return intro+'\n'+body+'\n'+end,answers
def weights(v):
    x=np.asarray(v['weights'],float)
    assert x.shape[:2]==(4,8)
    return x/x.sum(axis=-1,keepdims=True)
def transform(x,name,kind):
    n=DETECT.get(name,4);p=x.copy()
    if kind=='hard':p=np.eye(x.shape[-1])[p.argmax(-1)]
    if kind=='rotated':p[:,:,:n]=np.roll(p[:,:,:n],1,axis=2)
    assert np.allclose(p.sum(-1),1)
    return p.reshape(-1,p.shape[-1])
def inputs():
    files=['docs/vectors.md','tier4/relations.py','tier4/inject.py','tier4/aves.py','tier4/songstates.py','bridge/song.py','bridge/perch.py','bridge/vectors.py','bridge/glimmer.py','tools/vectors.cpp','tools/read.cpp','sources/chat_template.jinja','sources/model.json','sources/llama_sha.txt','common.py']
    files=[ROOT/k for k in files]
    for name,t in T4.items():
        rows=jread(D/(t+'.json'));assert len(rows)==200
        f=T/(name+'_relations.json');v=jread(f)
        assert [r['id'] for r in rows]==list(v)
        files+=[f,D/(t+'.json')]
        for r in v.values():
            z=weights(r)
            assert np.isfinite(z).all() and z.shape[-1]==(DETECT[name]+1 if name in DETECT else 4)
    freeze(T/'inputs.sha256',files)
def run(g,name):
    v=jread(T/(name+'_relations.json'));n=DETECT.get(name,4);letters=LETTERS[:n]+('N' if name in DETECT else '')
    dic=[' '+a for a in letters];dst=T/(name+'_llm.jsonl')
    done={}
    if dst.exists():
        for a in map(json.loads,dst.read_text().splitlines()):
            key=(a['id'],a['mode'],a['ask'])
            assert key not in done;done[key]=a
    jobs=[]
    for mode in VARIANTS:
        for i,row in v.items():
            for ask in (list(range(n)) if name in DETECT else [-1]):
                if (i,mode,ask) not in done:jobs.append((i,mode,ask))
    print(name,len(jobs),'pending',flush=True)
    with dst.open('a',buffering=1) as f:
        for j,(i,mode,ask) in enumerate(jobs):
            prompt,symbols=instruction(name,ask)
            frame=transform(weights(v[i]),name,mode)
            r=g.answer(prompt,dic,frame,symbols)
            r.update(id=i,mode=mode,ask=ask)
            print(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':')),file=f)
            if not (j+1)%200 or j==0 or j+1==len(jobs):print(name,j+1,'/',len(jobs),g.report(),flush=True)
    assert len(done)+len(jobs)==200*len(VARIANTS)*(n if name in DETECT else 1)
    freeze(T/(name+'_answers.sha256'),[T/'inputs.sha256',dst])
if __name__=='__main__':
    inputs()
    with Vectors() as g:
        for k in sys.argv[1:] or T4:run(g,k)
