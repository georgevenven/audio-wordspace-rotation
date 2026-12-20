"""Quantify what changes for a fixed reference ordering and fixed arithmetic cosine rule."""
from common import *
from metrics import compare,boot_means,interval
import csv
import numpy as np
from disjoint import R,PAPER

SPAN=ROOT/'span'
DIRECT=ROOT/'induction'
KEYS=['old_s100','s100','quarter','old_average','average','broken','residual','four_rotations',
      'triple','cycle','nearest','independent','independent_ensemble','independent_cosine',
      'wrong_old','repeat_old','solo_song','no_perch','solo_song_control','no_perch_control']


def ordered_bounds(x):
    return np.quantile(x,[.025,.5,.975],axis=0).tolist()


def load_rows():
    for p in [R/'reuse.sha256',SPAN/'beans-scores.sha256',DIRECT/'scores.sha256']:check(p)
    prior={(r['id'],r['mode']):r for r in csv.DictReader((DIRECT/'scored.csv').open())}
    rows=[]
    for r in csv.DictReader((SPAN/'beans-scored.csv').open()):
        if r['domain'] not in PAPER:continue
        k=r['id']
        raw=prior[k,'independent'];base=prior[k,'centered']
        assert r['group']==base['query']==raw['query'] and base['truth']==r['truth']==raw['truth']
        assert base['ensemble']==r['old_average'] and base['s100']==r['old_s100'] and base['cosine']==r['nearest']
        r.update(independent=raw['s100'],independent_ensemble=raw['ensemble'],independent_cosine=raw['cosine'],
                 wrong_old=base['broken'],repeat_old=base['repeat'],solo_song=base['song'],no_perch=base['noperch'],
                 solo_song_control=base['song_cosine'],no_perch_control=base['noperch_cosine'])
        rows.append(r)
    assert len(rows)==600
    return rows


def features(rows):
    x={k:np.array([int(r[k]) for r in rows]) for k in KEYS+['truth','duplicate']}
    x.update({k:np.array([float(r[k]) for r in rows]) for k in ['gap','quarter_gap','projected_gap','size','residue']})
    x['group']=np.asarray([r['group'] for r in rows])
    return x


def bands(x):
    group=np.digitize(x['gap'],[.10,.25,.50])
    out={}
    for i in range(4):
        which=group==i
        b=dict(n=int(which.sum()))
        if which.any():
            for m in ['old_s100','quarter','s100','old_average','average','four_rotations','nearest']:
                b[m]=dict(task=float((x[m][which]==x['truth'][which]).mean()),
                          agreement=float((x[m][which]==x['nearest'][which]).mean()))
            b['original_gap']=float(np.median(x['gap'][which]))
            b['enlarged_gap']=float(np.median(x['projected_gap'][which]))
        out[str(i)]=b
    return out


def effects(x):
    directed={k:x[k] for k in KEYS if k!='repeat_old'}
    report=dict(n=len(x['truth']),queries=len(set(x['group'])),exact=int(x['repeat_old'].sum()),
                label_counts={k:np.bincount(v,minlength=4).tolist() for k,v in dict(truth=x['truth'],**directed).items()})
    size={m:float(np.median(x[m])) for m in ['size','residue','gap','quarter_gap','projected_gap']}
    report['median']=size
    for name,target in [('task','truth'),('agreement','nearest')]:
        hit={k:v==x[target] for k,v in directed.items()}
        scores=compare(hit,'s100',x['group'])
        report[name]=dict(single=scores,
            ensemble=compare({k:hit[k] for k in ['average','old_average','four_rotations','nearest']},'average',x['group']))
        mask=x['duplicate']==0
        if not mask.all():
            report[name]['excluding_duplicates']=compare({k:v[mask] for k,v in hit.items()},'s100',x['group'][mask])
    nearest_good=x['truth']==x['nearest']
    after=x['s100']==x['nearest'];before=x['old_s100']==x['nearest']
    both=x['s100']==x['cycle']
    report['rebind']=dict(count=int(both.sum()),fraction=float(both.mean()),ci95=interval(boot_means(both,x['group'])))
    report['moves']={}
    for name,mask in [('towards',after&~before),('away',~after&before),('both',before&after),('neither',~before&~after)]:
        report['moves'][name]=dict(n=int(mask.sum()),nearest_correct=int((mask&nearest_good).sum()),
                                       old_right=int(((x['old_s100']==x['truth'])&mask).sum()),
                                       new_right=int(((x['s100']==x['truth'])&mask).sum()))
    report['bands']=bands(x)
    return report


def sensitivity(x,s):
    weights=s/s.sum(1,keepdims=True)
    out={}
    for field,t in [('task','truth'),('agreement','nearest')]:
        scores={k:weights @ (x[k]==x[t]).astype(float) for k in
                ['old_s100','s100','old_average','average','four_rotations','broken','nearest']}
        scores['single_gain']=scores['s100']-scores['old_s100']
        scores['ensemble_gain']=scores['average']-scores['old_average']
        out[field]={k:ordered_bounds(v) for k,v in scores.items()}
        out[field]['single_fraction_positive']=float((scores['single_gain']>0).mean())
    return out


def main():
    table=load_rows()
    report={}
    with np.load(R/'disjoint.npz') as masks:
        for name in [*PAPER,'combined']:
            rows=[r for r in table if r['domain']==name or name=='combined']
            assert [r['id'] for r in rows]==masks[name+'_id'].tolist()
            x=features(rows)
            result=effects(x)
            result['disjoint_sensitivity']=sensitivity(x,masks[name])
            report[name]=result
            print(name,'n',result['n'],'query groups',result['queries'])
            for k in ['task','agreement']:
                a=result[k]['single']
                print(k,{m:a[m]['right'] for m in ['independent','old_s100','quarter','s100','old_average','average',
                        'four_rotations','broken','residual','nearest']},'single change CI',a['old_s100']['diff_ci95'])
    save(R/'accessible.json',report)
    freeze(R/'accessible.sha256',[R/'reuse.sha256',SPAN/'beans-scores.sha256',DIRECT/'scores.sha256',
                             R/'accessible.json',Path(__file__),ROOT/'metrics.py'])


if __name__=='__main__':main()

