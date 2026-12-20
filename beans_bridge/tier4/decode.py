"""Extract blinded predictions, including non-LM readouts of the exact numeric inputs."""
from inject import *
from glimmer import render,soft
def render_set(a):return ''.join(LETTERS[i] for i in np.flatnonzero(a)) or '-'
def choose(p,n,detect):
    if detect:
        # Uniform chance plus a comparison against the explicit null.
        return render_set((p[:n]>=1/(n+1))&(p[:n]>.75*p[-1]))
    return LETTERS[int(p.argmax())]
def read_records(name):
    check(T/(name+'_answers.sha256'))
    f=T/(name+'_llm.jsonl');seen={}
    n=DETECT.get(name,4)
    for r in map(json.loads,f.read_text().splitlines()):
        key=(r['id'],r['mode'],r['ask'])
        assert key not in seen and r['mode'] in VARIANTS
        q,syms=instruction(name,r['ask'])
        assert r['input_sha']==H(render(q)) and r['symbols']==syms
        assert r['top']==syms[int(np.argmax(r['logits']))]
        seen[key]=r
    assert len(seen)==200*len(VARIANTS)*(n if name in DETECT else 1)
    return seen
def decode(name):
    v=jread(T/(name+'_relations.json'));m=read_records(name)
    n=DETECT.get(name,4);det=name in DETECT
    results={}
    for i,row in v.items():
        p=weights(row);scores=p.mean((0,1))
        result={};detail={}
        for variant in VARIANTS:
            shift=1 if variant=='rotated' else 0
            if det:
                a=[m[(i,variant,ask)] for ask in range(n)]
                yes=np.array([soft(r['logits'])[0] for r in a])
                raw=render_set(yes>=.5)
                normal=np.roll(yes,-shift)
                pred=render_set(normal>=.5);detail[variant]=normal.tolist()
            else:
                a=m[(i,variant,-1)]
                raw=a['top'];normal=np.roll(soft(a['logits']),-shift)
                pred=LETTERS[int(normal.argmax())];detail[variant]=normal.tolist()
            result[variant]=pred
            if shift:result['wrong_binding']=raw
        result['vote']=choose(scores,n,det)
        result['hard_vote']=choose(np.eye(p.shape[-1])[p.argmax(-1)].mean((0,1)),n,det)
        result['best_including_background']=LETTERS[int(scores.argmax())] if int(scores.argmax())<n else '-'
        result['always_one']=LETTERS[int(scores[:n].argmax())]
        for label,z in zip(NAMES,p):result[label]=choose(z.mean(0),n,det)
        result['self_supervised']=choose(p[:3].mean((0,1)),n,det)
        result['summary']=choose(p[:,:4].mean((0,1)),n,det)
        result['chronology']=choose(p[:,4:].mean((0,1)),n,det)
        result['all']=LETTERS[:n] if det else 'A'
        results[i]=dict(pred=result,confidence=detail)
    return results
def build():
    check(T/'inputs.sha256')
    results={}
    for name in T4:
        results[name]=decode(name)
    save(T/'blind.json',results,True)
    freeze(T/'locked.sha256',[T/'inputs.sha256',Path(__file__),T/'blind.json',ROOT/'metrics.py']+[T/(name+'_answers.sha256') for name in T4])
    return results
if __name__=='__main__':build()
