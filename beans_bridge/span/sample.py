"""A score-free geometry audit. Inference does not read this audit or materialize distances."""
from common import *
import sys
import numpy as np
from geometry import directions,change,inspect
sys.path[:0]=[str(ROOT/'induction'),str(ROOT/'compass')]
from run import dataset,independent,B,SERIES
from speech import J
Z=ROOT/'span'
def samples():
    for domain,k,i,x in dataset():
        h=independent(x,'centered')
        yield domain,k,h,directions(h[:4])
    with np.load(J/'vectors.npz') as f:
        ref=f['dictionary']
        basis=None
        for k,y in zip(f['keys'],f['samples'],strict=True):
            h=independent(np.vstack([ref,y]),'centered')
            if basis is None:basis=directions(h[:4])
            yield 'speech',str(k),h,basis
def main():
    check(B/'codes.sha256');check(J/'vectors.sha256')
    values={g:{} for g in [*SERIES,'speech']}
    for g,k,h,basis in samples():
        stats=inspect(h)
        values[g][k]=stats
        assert np.array_equal(change(h,'span',basis),change(h,'span'))
    for g,data in values.items():
        a=list(data.values())
        print(g,len(a),Counter(x['rank'] for x in a),'median norm, gaps, max discrepancy',
              np.around([np.median([x[c] for x in a]) for c in ['size','gap','quarter','projected']],4),
              'error',format(max(x['max_discrepancy'] for x in a),'.2e'))
    p=Z/'audit.json'
    if p.exists():assert jread(p)==values
    else:save(p,values,True)
    freeze(Z/'audit.sha256',[p,Path(__file__),Z/'geometry.py',ROOT/'docs/span.md',J/'vectors.sha256',
           B/'selection.sha256',B/'codes.sha256',B/'run.py'])
if __name__=='__main__':main()
