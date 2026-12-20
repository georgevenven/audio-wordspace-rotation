"""Cancel logit components that are even in the query and report all comparisons."""
from invert import *
from glimmer import soft
from metrics import compare, boot_means, interval, csvout, accuracy
from collections import defaultdict
import csv


def read_positive(study):
    table={}
    origin=B/'predictions.jsonl' if study=='beans' else J/'answers.jsonl'
    for path in [origin,Z/(study+'.jsonl')]:
        check(path.with_suffix('.sha256'))
        for r in map(json.loads,path.read_text().splitlines()):
            key=r['key']
            if path==origin:
                if study=='speech':key=['speech',key[0],'centered',key[1]]
            else:key=[*key[:2],'span',key[2]]
            if key[-1] in tests(study):
                assert tuple(key) not in table
                table[tuple(key)]=r
    return table


def predict(plus,minus,study,group,k,mode):
    readouts={}
    for a in tests(study):
        index=group,k,mode,a
        up,down=plus[index],minus[index]
        assert up['signal_sha']==down['positive_sha'] and up['input_sha']==down['input_sha']
        x=np.asarray(up['logits'],float)
        y=np.asarray(down['logits'],float)
        for name,v in [('normal',x),('opposite',y),('contrast',(x-y)/2)]:
            p=soft(v)
            if a in ['cycle','remap']:p=np.roll(p,-1)
            readouts[name+'_'+a]=p
    for name in ['normal','opposite','contrast']:
        readouts[name+'_mean']=np.mean([readouts[name+'_'+a] for a in SEEDS],0)
    return {a:int(np.argmax(v)) for a,v in readouts.items()}


def summarize(table,methods,target,pivot):
    groups=np.array([q['group'] for q in table])
    gold=np.array([q[target] for q in table])
    decisions={a:np.array([q[a] for q in table]) for a in methods}
    flag={a:v==gold for a,v in decisions.items()}
    result=compare(flag,pivot,groups)
    for a,v in decisions.items():
        assert abs(accuracy(v.tolist(),gold.tolist())-result[a]['score'])<1.e-9
        result[a]['counts']=np.bincount(v,minlength=4).tolist()
    return result


def analyze(items,methods,study):
    maps=[k for k in methods if 'map' in k]
    direction=[k for k in methods if k not in maps]
    unique=[r for r in items if not r['duplicate']]
    output=dict(n=len(items),clusters=len({q['group'] for q in items}),
        correct=summarize(items,direction+['nearest'],'truth','contrast_mean'),
        agreement=summarize(items,direction,'nearest','contrast_mean'),
        paired_single=summarize(items,['contrast_s100','normal_s100','contrast_broken'],'truth','contrast_s100'))
    if len(items)>len(unique):
        output['without_duplicates']=summarize(unique,direction+['nearest'],'truth','contrast_mean')
    if maps:
        output['grid']=summarize(items,maps,'object','contrast_map')
        output['grid_unique']=summarize(unique,maps,'object','contrast_map')
        a,b,target='map','remap','object'
    else:a,b,target='s100','cycle','truth'
    for name in ['normal','contrast']:
        u=name+'_'+a;v=name+'_'+b
        checks=np.array([[row[u]==row[v],row[u]==row[v]==row[target]] for row in items])
        dist=boot_means(checks,[r['group'] for r in items])
        output[name+'_rebind']={k:dict(mean=float(checks[:,j].mean()),ci95=interval(dist[:,j]))
                                for j,k in enumerate(['consistent','both_correct'])}
    return output


def grade(study):
    check(O/'inputs.sha256');check(O/(study+'.sha256'))
    minus=verify(study);plus=read_positive(study)
    assert set(plus)==set(minus)
    check(Z/(study+'-scores.sha256'))
    meta={r['id']:r for r in csv.DictReader((Z/(study+'-scored.csv')).open())}
    table=[];results={}
    blocks=defaultdict(list)
    for group,k,obs in examples(study):
        row=meta[k]
        assert row['domain']==group
        for mode,x in obs.items():
            p=predict(plus,minus,study,group,k,mode)
            nearest=int((x[:4].astype(float)@x[-1]).argmax())
            if mode!='independent':
                assert nearest==int(row['nearest'])
                old='old_' if mode=='centered' else ''
                assert p['normal_mean']==int(row[old+'average'])
            item=dict(domain=group,id=k,mode=mode,group=row['group'],duplicate=int(row['duplicate']),
                      truth=int(row['truth']),nearest=nearest,**p)
            if study=='speech':item['object']=int(row['object'])
            table.append(item)
            blocks[group,mode].append(item)
    assert len(table)==len(meta)*len(MODES[study])
    for (g,m),rows in blocks.items():
        summary=analyze(rows,list(p),study)
        results.setdefault(g,{})[m]=summary
        print(g,m,{k:round(d['score'],4) for k,d in summary['correct'].items() if k.endswith(('mean','broken','s100','nearest'))})
        if 'grid' in summary:print('grid',{k:round(d['score'],4) for k,d in summary['grid'].items()})
    dest=O/(study+'-scores.json')
    file=O/(study+'-scored.csv')
    save(dest,results);csvout(file,table)
    baseline=B/'predictions.sha256' if study=='beans' else J/'answers.sha256'
    freeze(O/(study+'-scores.sha256'),[O/(study+'.sha256'),baseline,Z/(study+'-scores.sha256'),dest,file,ROOT/'metrics.py'])


if __name__=='__main__':grade(sys.argv[1])

