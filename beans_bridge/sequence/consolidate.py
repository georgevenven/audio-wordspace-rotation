"""Summarize rotations, against voting on the same numbers plus no-foreground controls."""
from ratings import *
def render_set(mask):
    return ''.join(LETTERS[j] for j in np.flatnonzero(mask)) or '-'
def choose(name,x,thresh=.75):
    if name in DETECT:return render_set(x>=thresh)
    return LETTERS[int(np.argmax(x))]
def acoustic(name,row):
    x=np.array(row['scale'])
    out={}
    for k in ('scale','global_only','foreground','quiet'):
        out[k]=choose(name,np.mean(row[k],axis=1))
    out['ssl']=choose(name,x[:,:-1].mean(1))
    for j,k in enumerate(MODELS):out[k]=choose(name,x[:,j])
    out['median']=choose(name,np.median(x,axis=1))
    # Direct decisions on the average and actual graded evidence in the language input.
    y=(mixture(x)@KNOTS).reshape(x.shape)
    out['grade_mean']=choose(name,y.mean(1))
    out['grade_count']=choose(name,(x>=.75).mean(1),.5)
    if name not in DETECT:
        out['grade_count']=LETTERS[int(np.bincount(x.argmax(0),minlength=4).argmax())]
    return out
def llm(name,key,obs):
    n=DETECT.get(name,4)
    a=[]
    for j in range(n):
        if name in DETECT:
            x=np.array([soft(obs[key,j,k]['logits'])[0] for k in range(n)])
        else:x=soft(obs[key,j,-1]['logits'])
        a.append(np.roll(x,-j))
    p=np.stack(a)
    predictions=[choose(name,x,.5) for x in p]
    mean=p.mean(0)
    return dict(soft=choose(name,mean,.5),first=predictions[0],wrong_binding=choose(name,np.roll(mean,1),.5)),p.tolist(),predictions
def build(only_acoustic=False):
    check(EXTRA/'inputs.sha256')
    rows={}
    for name in TASKS:
        if not only_acoustic:
            check(answer_path(name).with_suffix('.sha256'));obs=verify(name)
        records=jread(EXTRA/(name+'-distances.json'))
        rows[name]={}
        for k,item in records.items():
            p=acoustic(name,item)
            if only_acoustic:rows[name][k]=p
            else:
                primary,probs,rotations=llm(name,k,obs)
                rows[name][k]=dict(pred={**primary,**p},probabilities=probs,rotations=rotations)
    stem='arithmetic' if only_acoustic else 'blind'
    store=EXTRA/(stem+'.json')
    if store.exists():assert jread(store)==rows
    else:save(store,rows,True)
    deps=[EXTRA/'inputs.sha256',store,Path(__file__)]
    if not only_acoustic:deps.extend(answer_path(name).with_suffix('.sha256') for name in TASKS)
    freeze(EXTRA/(stem+'.sha256'),deps)
    return rows
if __name__=='__main__':build('acoustic' in sys.argv)

