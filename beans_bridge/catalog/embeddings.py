"""Only the embedding tensors vary with the audio. A recording uses one shared evidence array."""
from combine import *
from vectors import Vectors,render
from scipy.special import expit
import sys
MODES=['lexical','external','discrete','substitute','incorrect','dominant']
INTRO=('A microphone recognized some example animals. Each word is an animal name or the word none. '
       'Each animal word stands for any member of that broad animal group. '
       'Treat none as an empty entry. Any number of groups can be present.\nEntries: @ @ @ @\n')
SINGLE=('The following are impressions of which animal was recorded, one per observer. '
        'What animal group do most of these words indicate? Use the strongest overall evidence.\n'
        'Words: @ @ @ @ @ @\nA) bird\nB) amphibian\nC) mammal\nD) insect\nReply with just the letter.')
def array(soft,external,mode):
    if mode=='dominant':return WORDS,dominant(soft)
    x=external['tta'] if mode=='external' else soft['soft']
    p=expit(logodds(x)-logodds(PRIOR))
    if mode=='discrete':p=(p>.5).astype(float)
    m=np.column_stack([np.diag(p),1-p])
    # A nuisance permutation of rows which is identical across all questions for this clip.
    order=np.argsort([H(str(j)+str(soft['soft'])) for j in range(4)])
    m=m[order]
    if mode=='incorrect':m[:,:4]=np.roll(m[:,:4],1,axis=1)
    return (ALT if mode=='substitute' else WORDS)+[' none'],m
def entries():
    check(CAT/'blind.sha256')
    check(P/'runs/names/inputs.sha256')
    scores=jread(CAT/'probabilities.json')
    original=jread(P/'acoustics.json')
    assert scores.keys()==original.keys()
    dest={}
    for t in LABELS:
        for r in jread(D/(t+'.json')):
            k=r['id']
            question=r['question'].replace('<Audio><AudioHere></Audio>','').strip()
            s=Path(r['paths'][0]).stem
            for m in MODES[:-1]:
                dest[k,m]=s,INTRO+question,['Yes','No']
    for s in scores:dest[s,'dominant']=s,SINGLE,list('ABCD')
    assert len(dest)==4940*5+3733
    return scores,original,dest
def read():
    p=CAT/'output.jsonl';v={}
    if p.exists():
        for r in map(json.loads,p.read_text().splitlines()):
            key=r['key'],r['method']
            assert key not in v
            assert r['top']==r['symbols'][np.argmax(r['logits'])]
            v[key]=r
    return v
def audit(complete=True):
    scores,ext,jobs=entries()
    existing=read()
    if complete:assert existing.keys()==jobs.keys()
    for key,item in existing.items():
        k,mode=key
        s,q,a=jobs[key];words,x=array(scores[s],ext[s]['mass'],mode)
        assert H(render(q))==item['input_sha'] and a==item['symbols']
        assert item['array_sha']==fingerprint(words,x)
    return scores,ext,jobs,existing
def fingerprint(words,x):
    return H('|'.join(words).encode()+np.ascontiguousarray(x,dtype='f').tobytes())
def lock():
    files=['catalog/blind.sha256','catalog/embeddings.py','catalog/combine.py','bridge/vectors.py',
           'bridge/glimmer.py','tools/vectors.cpp','sources/model.json','sources/chat_template.jinja',
           'presence/runs/names/inputs.sha256','presence/acoustics.json','docs/catalog.md']
    freeze(CAT/'vector-inputs.sha256',[ROOT/x for x in files])
def main():
    lock()
    scores,ext,jobs,old=audit(False)
    with Vectors() as g,(CAT/'output.jsonl').open('a',buffering=1) as f:
        for word in WORDS+ALT+[' none']:g.token(word)
        for i,((k,m),(s,q,a)) in enumerate(jobs.items(),1):
            if (k,m) in old:continue
            anchors,x=array(scores[s],ext[s]['mass'],m)
            response=g.answer(q,anchors,x,letters=a,normalize=False)
            r=dict(key=k,method=m,array_sha=fingerprint(anchors,x),**response)
            print(json.dumps(r,allow_nan=False,separators=(',',':')),file=f)
            if i%500==0 or i in (1,len(jobs)):print(i,'/',len(jobs),g.report(),flush=True)
    audit()
    freeze(CAT/'vector-answers.sha256',[CAT/'vector-inputs.sha256',CAT/'output.jsonl'])
if __name__=='__main__':main()

