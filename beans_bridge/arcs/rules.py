"""Shape tests. Every quantity is a within-clip measurement."""
from pattern import basics
import itertools
import numpy as np

NAMES=('single','multiple','duet')


def members(v,delta=0.):
    slow=[p for p in v['rise'] if p['value']>=9.+delta and p['margin']>=.7]
    fast=[p for p in v['steep'] if p['value']>=10.25+delta and p['margin']>=1. and p['speed']>=1550]
    extra=False
    for a,b in itertools.product(slow,fast):
        dt=b['time']-a['time']
        if .14<=dt<=.95 and (dt>.45 or b['hz']<a['hz']+a['speed']*dt-70):
            extra=True
    dual=v['faint']>=.2 and v['weak']>=1. and v['active']>=.45
    flat=v['flat']>=11.5+delta and v['active']>=.10 and v['flat']>=v['descending']+1.
    return slow,fast,extra,dual,flat


def decision(v,delta=0.,plateau=False):
    slow,fast,extra,dual,flat=members(v,delta)
    if dual and (slow or v['overlap']>=.1):
        return 'duet'
    if not slow:
        if plateau and flat:
            return 'single'
        return 'none'
    if extra:
        return 'multiple'
    return 'single'


def shape(v):
    # Morphology in a continuous three-part basis. No knowledge of left-to-right label order.
    rise,steep,flat,down,active,overlap,weak,faint=basics(v)
    motion=max(0,rise-8.)
    horizontal=max(0.,flat-8.)
    parallel=min(5.,faint*9.+overlap*6.)+max(0.,weak-1.6)*3.
    return np.array([motion-.55*horizontal, horizontal-.55*motion, parallel])


def bind(templates):
    assert len(templates)==3
    x=np.stack([shape(v) for v in templates])
    scores=x/(np.maximum(np.linalg.norm(x,axis=1,keepdims=True),.25))
    def utility(order):
        return sum(scores[order[j],j] for j in range(3))
    # Sort by audio evidence in the unlikely event of a tie.
    return max(itertools.permutations(range(3)),key=lambda p:(utility(p),tuple(x[list(p)].ravel())))


def match(support,v):
    code=bind(support)
    picked=decision(v,plateau=True)
    if picked=='none':
        return []
    rise,steep,flat,down,active,overlap,weak,faint=basics(v)
    if picked=='duet':
        return [code[2]]
    return [code[int(flat>rise+1.)]]
