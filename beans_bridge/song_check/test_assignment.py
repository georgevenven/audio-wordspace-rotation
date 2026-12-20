"""Cross-check the portable assignment and interval code against the workstation evaluator."""
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

from common import ROOT
from regrade import assignment, grade, match_time, sanity

sys.path.insert(0, str(ROOT/'new_songs'))
from scores import temporal, name_match


def check():
    sanity()
    rng=np.random.default_rng(2297181)
    for j in range(2000):
        n,m=rng.integers(1,22,2)
        a=rng.integers(0,8,(n,m))
        if j%2:
            a=a+rng.normal(0,.2,(n,m))
        result=assignment(a.tolist())
        assert len(result)==min(n,m)
        assert all(len(set(side))==len(result) for side in zip(*result))
        value=sum(a[i,k] for i,k in result)
        expected=a[linear_sum_assignment(a,maximize=True)].sum()
        assert abs(value-expected)<1.e-9
    for j in range(500):
        k=int(rng.integers(0,35))
        def events():
            pairs=np.sort(rng.random(2*k)).reshape(k,2)*5000
            return [[a,b,int(rng.integers(0,8))] for a,b in pairs]
        x=events()
        r=events()
        if r and j%2:
            r.append([r[0][0]+.3,r[0][1]+.6,0])
            r.sort()
        expected=temporal(x,r)[0]
        assert dict(match_time(x,r))==expected
        assert grade(x,len(x),r)['typed']==len(name_match(expected,x,r))
    print('2,000 assignment problems and 500 time/type comparisons matched.')


if __name__=='__main__':
    check()
