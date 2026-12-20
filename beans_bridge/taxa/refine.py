"""Recheck ambiguous threshold intervals with a little extra acoustic precision."""
import sys
import numpy as np
from common import ROOT, check, freeze, jread
from replay import posterior, choices, P
sys.path.insert(0,str(ROOT/'sparse'))
from build import pooled


def main():
    for name in ['taxa/scores.sha256','taxa/ensemble.sha256','sparse/export.sha256']:
        check(ROOT/name)
    matrix = choices()
    lookup = jread(P/'probabilities.json')
    keys = sorted(lookup)
    exact = np.stack([lookup[k] for k in keys])
    coarse = posterior(matrix,exact)
    idx = np.flatnonzero(~coarse.all(1))
    rows = np.stack([pooled(keys[j]) for j in idx])
    np.testing.assert_allclose(rows@matrix,exact[idx],rtol=0,atol=3.e-12)
    dest = P/'boundary.npz'
    if dest.exists():
        with np.load(dest) as saved:
            np.testing.assert_array_equal(saved['values'],rows)
            np.testing.assert_array_equal(saved['index'],idx)
    else:
        np.savez_compressed(dest,values=rows,index=idx)
    print('Added',len(rows),'precise rows')
    freeze(P/'boundary.sha256',[P/'scores.sha256',P/'ensemble.sha256',P/'refine.py',P/'replay.py',
            ROOT/'sparse/export.sha256',ROOT/'sparse/build.py',ROOT/'catalog/dictionary/answers.sha256',
            ROOT/'catalog/names.json',dest])


if __name__=='__main__':
    main()
