"""Distinguish first-token validity and accuracy from conditional choice accuracy."""
from read import *
from metrics import compare,boot_means,interval,csvout
import csv


def partition(entries):
    groups=[e['group'] for e in entries]
    y=np.array([e['truth'] for e in entries])
    nn=np.array([e['nearest'] for e in entries])
    out=dict(n=len(entries),groups=len(set(groups)))
    for kind in ('strict','lenient','forced'):
        pred={k:np.array([e[k][kind] for e in entries]) for k in ARM}
        stats=dict(accuracy=compare({k:v==y for k,v in pred.items()},'rigid',groups),
                agreement=compare({k:v==nn for k,v in pred.items()},'rigid',groups))
        if kind!='forced':
            stats['valid']=compare({k:v>=0 for k,v in pred.items()},'rigid',groups)
        out[kind]=stats
    out['continuous']={}
    for arm in ARM:
        view=[e[arm] for e in entries]
        masses=[r['mass'] for r in view]
        ranks=[r['rank'] for r in view]
        out['continuous'][arm]=dict(median_mass=float(np.median(masses)),mean_mass=float(np.mean(masses)),
            average_ci=interval(boot_means(masses,groups)),median_rank=float(np.median(ranks)),
            in_top5=int(np.sum(np.array(ranks)<=5)),same_count=sum(r['same'] for r in view),
            max_error=max(r['error'] for r in view))
    return out


def main():
    check(F/'outputs.sha256')
    check(ROOT/'span/beans-scores.sha256')
    data=stored()
    groups={};combined=[];table=[]
    for r in csv.DictReader((ROOT/'span/beans-scored.csv').open()):
        g=r['domain']
        key=r['id']
        record=dict(group=r['group'],truth=int(r['truth']),nearest=int(r['nearest']))
        item=dict(domain=g,id=key,**record)
        for arm in ARM:
            z=data.pop((g,key,arm))
            record[arm]=z
            item.update({arm+'_'+tag:z[tag] for tag in ['forced','strict','lenient','rank','mass']})
        groups.setdefault(g,[]).append(record)
        if g!='zebra':combined.append(record)
        table.append(item)
    assert not data and len(combined)==600
    groups['combined']=combined
    out={name:partition(rows) for name,rows in groups.items()}
    p=out['combined']
    for a in ARM:
        stats=p['continuous'][a]
        print(a,'median mass',round(stats['median_mass'],4),'median rank',stats['median_rank'],
             'valid',p['strict']['valid'][a]['right'],'correct',
             [p[k]['accuracy'][a]['right'] for k in ['strict','lenient','forced']],
             'same',stats['same_count'],'max error',stats['max_error'])
    save(F/'scores.json',out)
    csvout(F/'scored.csv',table)
    freeze(F/'scores.sha256',[F/'outputs.sha256',ROOT/'span/beans-scores.sha256',ROOT/'metrics.py',
           F/'scores.json',F/'scored.csv',Path(__file__)])


if __name__=='__main__':main()
