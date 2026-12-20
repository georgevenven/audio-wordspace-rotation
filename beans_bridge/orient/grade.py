"""Report the effect of an isometry separately from any gain, translation or relabeling."""
from readout import *
from metrics import compare,csvout,interval,boot_means,accuracy
import csv
import collections


def hits(t,choices,example,pivot):
    groups=[x['group'] for x in t]
    target=np.array([x[example] for x in t])
    preds={a:np.array([x[a] for x in t]) for a in choices}
    result=compare({k:v==target for k,v in preds.items()},pivot,groups)
    for k,v in preds.items():
        assert abs(result[k]['score']-accuracy(v.tolist(),target.tolist()))<1.e-10
        result[k]['counts']=np.bincount(v,minlength=4).tolist()
    return result


def summaries(items,keys,g):
    direct=[a for a in keys if not a.startswith('grid')]
    nav=[a for a in keys if a.startswith('grid')]
    groups=[v['group'] for v in items]
    no_repeat=[v for v in items if not v['duplicate']]
    out=dict(n=len(items),groups=len(set(groups)),
             accuracy=hits(items,direct+['random','nearest'],'truth','rigid'),
             agreement=hits(items,direct+['random'],'nearest','rigid'))
    if len(no_repeat)!=len(items):
        out['unique']=hits(no_repeat,direct+['random','nearest'],'truth','rigid')
    if g!='speech':
        out['native_gain']=hits(items,['native_gain','random_gain'],'truth','native_gain')
        out['translate']=hits(items,['translated','radius','translated_other','broken_t'],'truth','translated')
        checks={'rigid':('rigid','cycle'),'translated':('translated','cycle_t'),
                'change_words':('rigid','rigid_other'),'change_assignment':('rigid','shift')}
    else:
        out['map']=hits(items,nav+['map_random','changed_random','rule'],'object','grid')
        out['map_unique']=hits(no_repeat,nav+['map_random','changed_random','rule'],'object','grid')
        out['translate_map']=hits(items,['grid_t','grid_t_broken','map_random','grid'],'object','grid_t')
        checks={'rigid':('grid','grid_shift'),'translated':('grid_t','grid_t_shift'),
                'random':('map_random','changed_random')}
    out['equivariance']={}
    target='object' if g=='speech' else 'truth'
    for key,(left,right) in checks.items():
        v=np.array([[x[left]==x[right],x[left]==x[right]==x[target]] for x in items])
        b=boot_means(v,groups)
        out['equivariance'][key]={k:dict(score=float(v[:,i].mean()),ci95=interval(b[:,i]))
                                  for i,k in enumerate(['agree','both_correct'])}
    bad=[v for v in items if v['nearest']!=v['truth']]
    out['cosine_errors']=dict(n=len(bad),correct={k:sum(v[k]==v['truth'] for v in bad)
                             for k in ['rigid','random','translated']})
    return out


def main(study):
    check(E/'inputs.sha256');check(E/(study+'.sha256'));check(Z/(study+'-scores.sha256'))
    steps=validate(study)
    grades={r['id']:r for r in csv.DictReader((Z/(study+'-scored.csv')).open())}
    assert len(steps)==len(grades)*len(CASES[study])
    table=[];tasks=collections.defaultdict(list)
    for k,meta in grades.items():
        g=meta['domain']
        vault={a:steps[g,k,a] for a in CASES[study]}
        answer={a:(CODES.index(v['top'])-int(a.startswith('cycle') or a.endswith('_shift')))%4 for a,v in vault.items()}
        item=dict(domain=g,id=k,group=meta['group'],truth=int(meta['truth']),duplicate=int(meta['duplicate']),
                  nearest=int(meta['nearest']),random=int(meta['s100']),**answer)
        if g=='speech':
            n=int(meta['nearest'])
            item.update(object=int(meta['object']),rule=board(k)[n],
                        map_random=int(meta['map']),changed_random=int(meta['remap']))
            for prefix in ['grid','grid_t']:
                assert vault[prefix]['slot_sha']==vault[prefix+'_shift']['slot_sha']
        tasks[g].append(item);table.append(item)
    if study=='beans':tasks['combined']=[x for x in table if x['domain']!='zebra']
    results={}
    for g,items in tasks.items():
        results[g]=s=summaries(items,CASES[study],g)
        for name in (['accuracy','agreement','map'] if g=='speech' else ['accuracy','agreement']):
            print(g,name,{m:round(v['score'],4) for m,v in s[name].items()})
    r=E/(study+'-scores.json');p=E/(study+'-scored.csv')
    save(r,results);csvout(p,table)
    freeze(E/(study+'-scores.sha256'),[E/(study+'.sha256'),Z/(study+'-scores.sha256'),p,r,ROOT/'metrics.py'])


if __name__=='__main__':main(sys.argv[1])

