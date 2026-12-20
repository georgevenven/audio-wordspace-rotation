"""Recreate complete embedding neighborhoods on the exact 288 local excerpts."""
from pathlib import Path
import sys
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from audio_features import ALIGN,unit,read,means,batch,embed,song


def main():
    net=song.setup()
    mu=means()
    plan=read(ROOT/'panels.json')['groups']
    rel=read(ROOT/'relations.json')
    ids={k:[] for k in ['song','mel']}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,g in enumerate(plan):
            cells=list(pool.map(batch,[ALIGN/'cache'/Path(q['path']).name for q in g['files']]))
            assert [r[0] for r in cells]==rel[i]['clips']
            outputs=embed(net,cells)
            for k in ids:
                x=unit(np.stack([r[k][0] for r in outputs])-mu[k])
                z=(x*np.sqrt([.50,.24,.13,.13])[None,:,None]).reshape(4,-1)
                similarity=z@z.T
                assert np.allclose([similarity[a,b] for a,b in combinations(range(4),2)],rel[i][k]['cosine'],atol=1e-5,rtol=1e-5)
                ids[k].extend(z)
    arrays={}
    for k in ids:
        z=np.stack(ids[k])
        matrix=z@z.T
        assert np.isfinite(matrix).all() and np.allclose(matrix.diagonal(),1)
        arrays[k]=matrix
    np.savez_compressed(ROOT/'neighborhood.npz',**arrays)
    print('Verified 288 waveform digests and 864 within-case similarities. Saved both all-pairs matrices.')


if __name__=='__main__':
    main()
