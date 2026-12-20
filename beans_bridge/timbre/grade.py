"""Compare each predeclared acoustic representation with a direct cosine readout and the old five-mean result."""
from listen import *
from metrics import compare,reference,parse_choice_set,interval,boot_means,csvout,accuracy
from glimmer import soft
import csv


def tabulate():
    check(F/'predictions.sha256');check(F/'geometry.sha256')
    check(ROOT/'span/beans-scores.sha256')
    data=verify()
    geometry=jread(F/'audit.json')
    with (ROOT/'span/beans-scored.csv').open() as f:old={r['id']:r for r in csv.DictReader(f)}
    assert len(data)==11520 and len(old)==640
    table=[]
    for g,task in SERIES.items():
        rows=jread(D/(task+'.json'))
        for r,ans in zip(rows,reference(rows),strict=True):
            k=r['id'];y=CODES.index(next(iter(parse_choice_set(ans,multiple=False))).upper())
            item=old[k]
            assert g==item['domain'] and y==int(item['truth']) and item['group']==Path(r['paths'][-1]).stem
            geom=geometry[g][k];ties=geom['duration_choices']
            q=dict(domain=g,id=k,group=item['group'],duplicate=int(item['duplicate']),truth=y,
                   duration=float(y in ties)/len(ties),old_average=int(item['average']),old_nearest=int(item['nearest']))
            for kind in KINDS:
                def p(a):return soft(data[g,k,kind,a]['logits'])
                for a in SEEDS:q[kind+'_'+a]=int(p(a).argmax())
                q[kind]=int(np.mean([p(a) for a in SEEDS],axis=0).argmax())
                q[kind+'_nearest']=geom[kind]['nearest']
                if kind=='timbre':
                    for a in EXTRA:q[a]=int(np.roll(p(a),-int(a[-1]) if a.startswith('cycle') else 0).argmax())
                    q['rotated']=int(np.mean([p('s100')]+[np.roll(p('cycle'+str(z)),-z) for z in range(1,4)],axis=0).argmax())
            table.append(q)
    return table


def grade(rows):
    y=np.array([r['truth'] for r in rows])
    groups=[r['group'] for r in rows]
    def vector(k):return np.array([r[k] for r in rows])
    names=list(rows[0])[7:]
    assert names[0]=='old_nearest'
    pred={k:vector(k) for k in ['old_average',*names]}
    methods={k:v==y for k,v in pred.items()}
    scores=compare(methods,'timbre',groups)
    for k,p in pred.items():assert abs(accuracy(p.tolist(),y.tolist())-scores[k]['score'])<1.e-10
    agreement={k:pred[k]==pred[k+'_nearest'] for k in KINDS}
    agreement['old']=pred['old_average']==pred['old_nearest']
    duration=vector('duration')
    rebound=np.mean([pred['timbre_s100']==pred['cycle'+str(n)] for n in range(1,4)],axis=0)
    return dict(n=len(y),queries=len(set(groups)),scores=scores,agreement=compare(agreement,'timbre',groups),
            duration_fractional=float(duration.mean()),duration_ci=interval(boot_means(duration,groups)),
            follows_rotation=float(rebound.mean()),rotation_ci=interval(boot_means(rebound,groups)),
            acoustic=compare({k:methods[k] for k in ['timbre_nearest','old_nearest']},'timbre_nearest',groups))


def main():
    table=tabulate()
    out={}
    for g in [*SERIES,'paper']:
        rows=[r for r in table if (r['domain']!='zebra' if g=='paper' else r['domain']==g)]
        m=grade(rows);out[g]=m
        clean=[r for r in rows if not r['duplicate']]
        if len(rows)!=len(clean):m['without_duplicates']=grade(clean)
        print(g,len(rows),{k:round(v['score'],4) for k,v in m['scores'].items() if '_' not in k or k.endswith('nearest') or k=='old_average'},
              'duration',round(m['duration_fractional'],4),'agreement',round(m['agreement']['timbre']['score'],4))
    save(F/'scores.json',out);csvout(F/'scored.csv',table)
    freeze(F/'scores.sha256',[F/'scores.json',F/'scored.csv',F/'predictions.sha256',F/'geometry.sha256',ROOT/'span/beans-scores.sha256',ROOT/'metrics.py'])


if __name__=='__main__':main()
