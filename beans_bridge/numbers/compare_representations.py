"""Print the complete paired evidence for each rendering, including the failed prompts."""
from prepare import *
from choices import answers
from metrics import compare,interval,boot_means,csvout
import csv


def summarize(rows):
    cols=['random','rigid','translated','nearest']+ARMS
    out={'n':len(rows)}
    y=np.array([v['truth'] for v in rows])
    z=np.array([v['nearest'] for v in rows])
    ix=[v['group'] for v in rows]
    pred={k:np.array([v[k] for v in rows]) for k in cols}
    out['groups']=len(set(ix))
    for mode,key in [('accuracy',y),('agreement',z)]:
        out[mode]=compare({k:s==key for k,s in pred.items()},'rigid',ix)
        print(mode,{k:round(v['score'],4) for k,v in out[mode].items()})
    out['coordinates']=compare({k:pred[k]==y for k in ['coordinates','broken','pairwise','signed','positive']},
                                'coordinates',ix)
    out['summary']={}
    for k,p in pred.items():
        s=dict(counts=np.bincount(p,minlength=4).tolist())
        out['summary'][k]=s
        if k not in ARMS:continue
        for prop in ['mass','tokens','extra']:
            v=[r[k+'_'+prop] for r in rows]
            s[prop]=dict(mean=float(np.mean(v)),median=float(np.median(v)),lo=min(v),hi=max(v))
        exact=np.array([r[k+'_top'] for r in rows])
        s.update(rounding_matches=int(np.sum(exact==z)),manual_correct=int(np.sum(exact==y)),
                 agrees_with_printed_choice=int(np.sum(exact==p)))
    changes=pred['cycle']==pred['positive']
    out['equivariance']=dict(mean=float(changes.mean()),ci95=interval(boot_means(changes,ix)))
    return out


def main():
    for lock in [E/'questions/inputs.sha256',E/'questions/answers.sha256',ROOT/'orient/beans-scores.sha256']:
        check(lock)
    records=answers(E/'questions')
    vals=jread(E/'readings.json')
    src=list(csv.DictReader((ROOT/'orient/beans-scored.csv').open()))
    table=[]
    for r in src:
        k=r['id']
        item={name:(r[name] if name in ['domain','id','group'] else int(r[name])) for name in
              ['domain','id','group','truth','nearest','random','rigid','translated','duplicate']}
        assert item['nearest']==vals[k]['cosine'] and item['domain']==vals[k]['domain']
        for a,view in vals[k]['arms'].items():
            resp=records[view['key']]
            assert view['total']==resp['tokens']
            item[a]=(ABC.index(resp['top'])-int(a=='cycle'))%4
            item[a+'_mass']=float(np.exp(resp['logmass']))
            item[a+'_tokens']=view['total']
            item[a+'_extra']=view['extra']
            item[a+'_top']=view['top']
        table.append(item)
    assert len(table)==640 and len(records)==len(table)*len(ARMS)
    out={g:summarize([v for v in table if v['domain']==g]) for g in sorted({r['domain'] for r in table})}
    out['paper']=summarize([r for r in table if r['domain']!='zebra'])
    save(E/'scores.json',out)
    csvout(E/'scored.csv',table)
    freeze(E/'scores.sha256',[E/'scores.json',E/'scored.csv',E/'questions/answers.sha256',
        ROOT/'orient/beans-scores.sha256',ROOT/'metrics.py'])


if __name__=='__main__':main()
