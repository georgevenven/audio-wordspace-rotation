"""The exact cosine score is a fixed comparator. Test changes in accessibility to a frozen language model."""
from read import *
from glimmer import soft
from metrics import *

def decode(data,domain,k,previous):
    votes={}
    for (g,item,arm),r in data.items():
        if (g,item)!=(domain,k):continue
        votes[arm]=np.roll(soft(r['logits']),-r['rotation'])
    first={a:CODES.index(v['top']) for a,v in previous.items()}
    for method in ALL[:3]:votes['old_'+method]=soft(previous[method]['logits'])
    if domain!='speech':votes['four_rotations']=np.mean([votes['r'+str(i)] for i in range(4)],axis=0)
    for prefix in ['','old_']:
        votes[prefix+'average']=np.mean([votes[prefix+tag] for tag in ALL[:3]],axis=0)
    if domain=='speech':
        for a in ['map','remap','map_broken']:votes['old_'+a]=soft(previous[a]['logits'])
    out={a:int(p.argmax()) for a,p in votes.items()}
    assert all(first[a]==out['old_'+a] for a in ALL[:3])
    if domain=='speech':
        for a in ['remap','old_remap']:out[a]=(out[a]-1)%4
    return out

def tests(table,names,y='truth',pivot='s100'):
    groups=[r['group'] for r in table]
    gold=np.array([r[y] for r in table])
    pred={a:np.array([r[a] for r in table]) for a in names}
    flags={a:p==gold for a,p in pred.items()}
    scores=compare(flags,pivot,groups)
    for a,p in pred.items():assert abs(accuracy(p.tolist(),gold.tolist())-scores[a]['score'])<1.e-10
    return scores

def summarize(table,methods,domain):
    direct=[k for k in methods if 'map' not in k]
    maps=[k for k in methods if 'map' in k]
    groups=[r['group'] for r in table]
    report=dict(n=len(table),independent_groups=len(set(groups)),
        scores=tests(table,direct+['nearest']),agreement=tests(table,direct,'nearest'))
    report['ensemble_contrast']=tests(table,['average','old_average'],'truth','average')['old_average']
    report['summary']={k:float(np.median([r[k] for r in table])) for k in ['size','residue','gap','quarter_gap','projected_gap']}
    keep=[r for r in table if not r['duplicate']]
    if len(keep)!=len(table):report['without_duplicates']=tests(keep,direct+['nearest'])
    report['duplicates']=len(table)-len(keep)
    if maps:
        report['grid']=tests(table,maps,'object','map')
        report['grid_distinct']=tests(keep,maps,'object','map')
        report['both_maps_correct']=float(np.mean([r['map']==r['remap']==r['object'] for r in table]))
        a,b='map','remap'
    else:a,b='s100','cycle'
    changes=np.equal([r[a] for r in table],[r[b] for r in table])
    report['follows_reassignment']=dict(agreement=float(changes.mean()),ci95=interval(boot_means(changes,groups)))
    return report

def main(study):
    check(Z/(study+'.sha256'));check(Z/'inputs.sha256');check(Z/'audit.sha256')
    data=verify(study)
    geometry=jread(Z/'audit.json')
    if study=='beans':
        from run import validate
        prior=validate()
    else:
        from play import verify as earlier
        prior=earlier()
    table=[];report={}
    for domain in SERIES if study=='beans' else ['speech']:
        records=[];seen=set()
        if domain=='speech':
            key=jread(J/'key.json')
            labels={k:['up','right','down','left'].index(info['word']) for k,info in key.items()}
        else:
            rows=jread(D/(SERIES[domain]+'.json'))
            key={r['id']:r for r in rows}
            labels={r['id']:CODES.index(next(iter(parse_choice_set(v,multiple=False))).upper()) for r,v in zip(rows,reference(rows),strict=True)}
        for k,meta in key.items():
            if study=='beans':
                group=Path(meta['paths'][-1]).stem
                duplicate=meta['paths'][-1] in meta['paths'][:4]
                old={m:prior[domain,k,'centered',m] for m in ALL[:3]}
            else:
                group=meta['group']
                duplicate=meta['sha'] in seen
                seen.add(meta['sha'])
                old={m:prior[k,m] for m in [*ALL[:3],'map','remap','map_broken']}
            subset={(domain,k,a):data[domain,k,a] for a in METHODS[study]}
            choices=decode(subset,domain,k,old)
            h=geometry[domain][k]
            item=dict(domain=domain,id=k,group=group,duplicate=int(duplicate),truth=labels[k],nearest=h['nearest'],
                      size=h['size'],residue=h['residue'],gap=h['gap'],quarter_gap=h['quarter'],
                      projected_gap=h['projected'],**choices)
            if domain=='speech':item['object']=board(k)[labels[k]]
            table.append(item);records.append(item)
        report[domain]=result=summarize(records,list(choices),domain)
        print(domain,'accuracy',{k:round(v['score'],4) for k,v in result['scores'].items()})
        print(domain,'vs cosine',{k:round(v['score'],4) for k,v in result['agreement'].items() if k in ['old_s100','s100','average','quarter','residual','four_rotations']})
        if domain=='speech':print('grid',{k:round(v['score'],4) for k,v in result['grid'].items()})
    out=Z/(study+'-scores.json');file=Z/(study+'-scored.csv')
    save(out,report);csvout(file,table)
    freeze(Z/(study+'-scores.sha256'),[Z/(study+'.sha256'),file,out,ROOT/'metrics.py'])
if __name__=='__main__':main(sys.argv[1])
