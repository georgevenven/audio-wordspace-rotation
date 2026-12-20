"""Each sound becomes an unlabeled query once per treatment, without any nearest-neighbor data."""
from functools import lru_cache
import sys

import numpy as np
from common import ROOT,H,jread,check,freeze,save

sys.path[:0]=[str(ROOT/p) for p in ('song_groups','syllables')]
from listen import F as GROUPS,PILOT,COMPLETE,form,FRAME,bases
from glimmer import render

F=ROOT/'song_lookup'
METHODS=('events','event_random','broken','mean','reduced','translated','frames','again','again_random')
QUESTION=('Classify the last sound by matching it to one of the numbered examples. '
          'Similar directions indicate similar sounds. Ignore any apparent meanings of the sounds. '
          'The number after each example is its ID.\n')
END=('\nGive the ID of the most similar example. Output exactly one integer and nothing else.')


def order(c,i,n,arm):
    turn=1 if arm in ('again','again_random') else 0
    rng=np.random.default_rng(int(H(f'song-id-v1/{c}/{i}/{turn}')[:16],16))
    items=rng.permutation(np.delete(np.arange(n),i))
    impostor=int(items[rng.integers(0,len(items))])
    q=impostor if arm=='broken' else i
    return items,q


def template(lengths):
    items='\n'.join(' @'*int(width)+' '+str(j+1) for j,width in enumerate(lengths[:-1]))
    return render(QUESTION+items+'\n'+' @'*int(lengths[-1])+END)


def prepared(c):
    record=jread(GROUPS/'design.json')['clips'][c]
    times=record['bounds']
    x=np.load(FRAME)[c]
    vectors,means,proof=form(c,bases(c),x,times,np.load(PILOT/'words.npy'))
    assert all(record[k]==v for k,v in proof.items())
    frames=np.split(vectors['frames'],np.cumsum(record['lengths'])[:-1])
    return {**vectors,'frames':frames},times


def cases(c):
    vectors,times=prepared(c)
    n=len(times)
    for arm in METHODS:
        name={'again':'events','again_random':'event_random','broken':'events'}.get(arm,arm)
        bank=vectors[name]
        for i in range(n):
            items,q=order(c,i,n,arm)
            view=[*map(int,items),q]
            if arm=='frames':
                segments=[bank[p] for p in view]
                lengths=tuple(map(len,segments))
                x=np.concatenate(segments)
            else:
                lengths=(1,)*len(view)
                x=bank[view]
            yield c+'/'+arm+'/'+str(i),lengths,x,view
