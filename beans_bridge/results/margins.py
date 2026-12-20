"""Sharp conditional bounds from two rounded accuracy counts. Never infer underlying error overlap."""
from common import *
from decimal import Decimal
from itertools import product
import csv,sys
import numpy as np
from scipy.stats import binom,binomtest
R=ROOT/'results'


def compatible(n,p,places):
    # Include both possible half-roundings. Work in integers for the boundary case.
    q=10**places
    printed=Decimal(str(p))*q
    assert int(printed)==printed
    return [k for k in range(n+1) if 2*abs(k*q-n*int(printed))<=n]


def attainable(n,x,y):
    assert 0<=x<=n and 0<=y<=n
    joint=np.arange(max(0,x+y-n),min(x,y)+1)
    plus=x-joint
    minus=y-joint
    discordant=plus+minus
    p=np.minimum(1.,2*binom.cdf(np.minimum(plus,minus),discordant,.5))
    return plus,minus,p


def bounds(n,x,ys):
    assert len(ys)>0
    values=[attainable(n,x,y) for y in ys]
    plus,minus,p=[np.concatenate(z) for z in zip(*values,strict=True)]
    return dict(n=n,ours_right=x,paper_min=min(ys),paper_max=max(ys),
          distinct_pairings=len(p),disagree_min=int(min(plus+minus)),disagree_max=int(max(plus+minus)),
          p_min=float(min(p)),p_max=float(max(p)))


def test():
    assert compatible(200,.275,3)==[55] and compatible(200,.276,3)==[]
    assert compatible(200,.28,2)==[55,56,57]
    assert compatible(4940,.915,3)==[4518,4519,4520,4521,4522]
    for n in range(1,7):
        counts={}
        for a,b in product(product((0,1),repeat=n),repeat=2):
            lost=sum(i<j for i,j in zip(a,b))
            won=sum(i>j for i,j in zip(a,b))
            counts.setdefault((sum(a),sum(b)),set()).add((won,lost))
        for (x,y),pairs in counts.items():
            plus,minus,p=attainable(n,x,y)
            assert set(zip(plus,minus))==pairs
            for w,l,z in zip(plus,minus,p,strict=True):
                q=binomtest(w,w+l,.5).pvalue if w+l else 1.
                assert abs(q-z)<1.e-12
    print('All possible binary prediction pairs through n = 6 verified.')


def evaluate(rows):
    out=[]
    for row in rows:
        if row['metric']!='accuracy' or row['target'] is None:continue
        n=row['n']
        for arm in ['initial','language','control']:
            v=row[arm]
            if not v:continue
            meta=dict(task=row['task'],column=arm,method=v['method'],target=row['target'],table_n=row['table_n'])
            ys=compatible(n,row['target'],row['decimals'])
            x=round(v['value']*n)
            assert abs(n*v['value']-x)<1.e-6
            if n!=row['table_n'] or v['scored']!=n or not ys:
                why=('different_denominator' if n!=row['table_n'] else ('fewer_scores' if v['scored']!=n else 'no_compatible_paper_count'))
                out.append(dict(**meta,status=why,n=n,ours_right=x))
                continue
            info=bounds(n,x,ys)
            out.append(dict(**meta,status='conditional',**info))
            if arm=='language':
                print(row['task'],x,ys,'of',n,'possible discordances',info['disagree_min'],info['disagree_max'],
                      'p = %.4g to %.4g'%(info['p_min'],info['p_max']))
    return out


def main(draft):
    test()
    src=ROOT/'cache/comparison-draft.json' if draft else R/'comparison.json'
    if not draft:check(R/'comparison.sha256')
    rows=evaluate(jread(src)['rows'])
    print('Eligibility',Counter(r['status'] for r in rows))
    if draft:save(ROOT/'cache/margins-draft.json',rows);return
    save(R/'margins.json',rows)
    with (R/'margins.csv').open('w',newline='') as f:
        names=list(dict.fromkeys(k for r in rows for k in r))
        w=csv.DictWriter(f,fieldnames=names)
        w.writeheader();w.writerows(rows)
    freeze(R/'margins.sha256',[R/'margins.json',R/'margins.csv',R/'comparison.sha256',ROOT/'docs/margins.md',Path(__file__)])


if __name__=='__main__':main('--draft' in sys.argv)
