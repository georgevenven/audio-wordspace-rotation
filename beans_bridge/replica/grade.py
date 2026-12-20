"""All controls for single-encoder retrieval, after the trial log is complete."""
from listen import *
from glimmer import soft
from metrics import compare,csvout,boot_means,interval,accuracy
from collections import defaultdict
import csv


def results(rows,items):
    y=np.array([r['truth'] for r in rows])
    closest=np.array([r['nearest'] for r in rows])
    group=[r['group'] for r in rows]
    hit={k:np.array([r[k] for r in rows]) for k in items}
    keep=np.array([not r['duplicate'] for r in rows])
    out=dict(n=len(rows),distinct_groups=len(set(group)),duplicates=int((~keep).sum()))
    for name,target in [('accuracy',y),('agreement',closest)]:
        success={k:v==target for k,v in hit.items()}
        out[name]=compare(success,'projected',group)
        for k,a in hit.items():
            assert abs(out[name][k]['score']-accuracy(a.tolist(),target.tolist()))<1.e-10
        out[name+'_ensemble']=compare({k:success[k] for k in ['mean_centered','mean_projected','nearest']},
                                     'mean_projected',group)
        if not keep.all():
            out[name+'_distinct']=compare({k:v[keep] for k,v in success.items()},'projected',np.array(group)[keep])
        out[name+'_norm']=compare({k:success[k] for k in ['short','unscaled','projected','centered']},'unscaled',group)
    agree=hit['projected']==hit['cycle']
    out['rebind']=dict(score=float(agree.mean()),ci95=interval(boot_means(agree,group)))
    out['where_cosine_wrong']=dict(n=int((closest!=y).sum()),
        right={k:int(((closest!=y)&(p==y)).sum()) for k,p in hit.items()})
    out['by_fold']={}
    for key in ['fold','distractors','family']:
        if key in rows[0]:
            subset=np.array([r[key] for r in rows])
            val={}
            for flag in sorted(set(subset)):
                use=subset==flag
                def part(t):return {k:float((p[use]==t[use]).mean()) for k,p in hit.items()}
                val[str(flag)]=dict(n=int(use.sum()),accuracy=part(y),agreement=part(closest))
            out['by_fold'][key]=val
    return out


def main(study):
    check(R/(study+'.sha256'));check(R/'inputs.sha256');check(R/'trials.sha256')
    geometry=jread(R/'audit.json')['domains']
    data=record(study)
    assert len(data)==TRIALS[study]*2*len(ARMS)
    if study=='beans':
        check(B/'scores.sha256')
        meta={r['id']:dict(truth=int(r['truth']),group=r['query'],duplicate=int(r['duplicate']))
              for r in csv.DictReader((B/'scored.csv').open())}
        old={(r['id'],r['mode']):r for r in csv.DictReader((B/'scored.csv').open())}
    else:
        meta={k:dict(truth=m['answer'],group=m['group'],fold=m['fold'],family=m['family'],
                     distractors=m['distractors'],duplicate=0) for k,m in jread(R/'truth.json').items()}
    table=[];groups=defaultdict(list)
    for g,k,enc,x in items(study):
        obj={tag:data[g,k,enc,tag] for tag in ARMS}
        a={tag:(CODES.index(v['top'])-int(tag=='cycle'))%4 for tag,v in obj.items()}
        for name,tags in [('mean_centered',CENTERS),('mean_projected',SPANS)]:
            a[name]=int(np.mean([soft(obj[tag]['logits']) for tag in tags],axis=0).argmax())
        geom=geometry[g][k][enc]
        a['nearest']=geom['nearest'];a['raw_nearest']=geom['raw']
        if study=='beans':
            assert a['raw']==int(old[k,'independent'][enc]) and a['centered']==int(old[k,'centered'][enc])
            assert a['nearest']==int(old[k,'centered'][enc+'_cosine'])
        v=dict(id=k,domain=g,encoder=enc,**meta[k],norm=geom['size'],**a)
        table.append(v);groups[enc,g].append(v)
        if study=='beans' and g!='zebra':groups[enc,'combined'].append(v)
    result={}
    for (encoder,g),block in groups.items():
        p=results(block,list(a))
        result.setdefault(encoder,{})[g]=p
        for field in ['accuracy','agreement']:
            print(encoder,g,field,{k:round(v['score'],4) for k,v in p[field].items() if k not in ['center101','center102','span101','span102']})
    file=R/(study+'-scored.csv');dest=R/(study+'-scores.json')
    csvout(file,table);save(dest,result)
    freeze(R/(study+'-scores.sha256'),[file,dest,Path(__file__),R/(study+'.sha256'),ROOT/'metrics.py']+
           ([B/'scores.sha256'] if study=='beans' else []))


if __name__=='__main__':main(sys.argv[1])

