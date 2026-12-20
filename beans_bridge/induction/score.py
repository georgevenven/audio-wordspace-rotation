"""Grade letter retrieval and compare with a non-language cosine rule after predictions are locked."""
from run import *
from metrics import *
PUBLISHED={'crow':.715,'otter':.645,'unseen':.65}
def answer(value):
    labels=parse_choice_set(value,multiple=False)
    assert labels is not None and len(labels)==1
    return CODES.index(next(iter(labels)).upper())

def direct(x,mode,kind):
    v=independent(subset(x,kind),mode)
    cos=v[:4]@v[4]
    return int(cos.argmax()),float(np.sort(cos)[-1]-np.sort(cos)[-2])

def decode(task,item,number,x,mode,rows):
    runs={k:rows[task,item,mode,k] for k in RUNS}
    scores={k:CODES.index(a['top']) for k,a in runs.items()}
    # Put the cycle back into the original frame. Hold repeated-reference answers separate.
    scores['cycle_original']=scores['cycle']
    scores['cycle']=(scores['cycle']-1)%4
    repeat=int(scores.pop('repeat')==number%4)
    prob=np.mean([soft(runs[k]['logits']) for k in RUNS[:3]],axis=0)
    scores['ensemble']=int(prob.argmax())
    scores['cosine'],margin=direct(x,mode,'all')
    for kind in ['noperch','song']:
        scores[kind+'_cosine']=direct(x,mode,kind)[0]
    return scores,dict(repeat=repeat,margin=margin,mean_agreement=int(scores['cosine']==scores['ensemble']),
                       rebind=int(scores['cycle']==scores['s100']),same_all=int(len({scores[k] for k in RUNS[:3]})==1),
                       seed_agreement=int(scores['s100']==scores['cosine']))

def evaluate(examples,predictions):
    gold=np.array([r['truth'] for r in examples])
    groups=np.array([r['query'] for r in examples])
    unique=np.array([not r['duplicate'] for r in examples])
    hits={key:np.array([r[key] for r in examples])==gold for key in predictions}
    scores=compare(hits,'ensemble',groups)
    for key in predictions:
        assert abs(accuracy([r[key] for r in examples],list(gold))-scores[key]['score'])<1.e-10
    repeat=compare({'repeat':np.array([r['repeat'] for r in examples])},'repeat',groups)['repeat']
    effects={k:float(np.mean([r[k] for r in examples])) for k in ['rebind','mean_agreement','same_all','seed_agreement','margin']}
    effects['both_correct_after_rebind']=float(np.mean(hits['cycle']&hits['s100']))
    effects['first_vs_broken']=compare({k:hits[k] for k in ['s100','broken']},'s100',groups)['broken']
    result=dict(scores=scores,repeat=repeat,effects=effects)
    if not unique.all():
        result['excluding_duplicates']=compare({k:v[unique] for k,v in hits.items()},'ensemble',groups[unique])
    return result
def main():
    for name in ['predictions','inputs']:check(B/(name+'.sha256'))
    cfg=settings()
    model=validate()
    assert len(model)==640*len(MODES)*len(RUNS)
    summary={};scored=[]
    states=codes()
    for task,name in SERIES.items():
        prompts=jread(D/(name+'.json'))
        truth=list(map(answer,reference(prompts)))
        out=dict(n=len(prompts),published=PUBLISHED.get(task),
                 unique_queries=len({r['paths'][-1] for r in prompts}),
                 duplicates=sum(r['paths'][-1] in r['paths'][:4] for r in prompts))
        summary[task]=out
        for mode in MODES:
            items=[]
            for i,(r,label) in enumerate(zip(prompts,truth,strict=True)):
                files=[Path(p).stem for p in r['paths']]
                x=np.stack([states[f] for f in files])
                a,effects=decode(task,r['id'],i,x,mode,model)
                item=dict(task=task,mode=mode,id=r['id'],query=files[-1],duplicate=int(files[-1] in files[:4]),
                          truth=label,**a,**effects)
                items.append(item);scored.append(item)
            out[mode]=evaluate(items,list(a))
            print(task,mode,{k:round(z['score'],4) for k,z in out[mode]['scores'].items()},
                  'copy',out[mode]['repeat']['score'],'cycle agreement',out[mode]['effects']['rebind'])
    save(B/'scores.json',dict(interfaces=cfg,tasks=summary))
    csvout(B/'scored.csv',scored)
    freeze(B/'scores.sha256',[B/'predictions.sha256',B/'scores.json',B/'scored.csv',ROOT/'metrics.py'])
if __name__=='__main__':main()
