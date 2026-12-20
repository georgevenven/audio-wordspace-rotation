"""Evaluate a fixed detector on generated examples, using no animal data."""
from check_shapes import *
from rules import *
from pathlib import Path
import sys


def evaluate(examples):
    cases=[]
    for family,level,v in examples:
        pred=decision(v)
        actual=family if family in NAMES else 'none'
        cases.append([actual,pred,level,family])
    results={}
    for key in ['all',*LEVELS]:
        used=[item for item in cases if key=='all' or key==item[2]]
        observed={}
        for actual in ('none',*NAMES):
            c=Counter(p for y,p,_,_ in used if y==actual)
            observed[actual]={k:c[k] for k in ('none',*NAMES)}
        correct=sum(y==p for y,p,_,_ in used)
        events=sum(y!='none' and p!='none' for y,p,_,_ in used)
        outcomes=dict(n=len(used),correct=correct,any_events=events,
                    fp=sum(y=='none' and p!='none' for y,p,_,_ in used),confusion=observed)
        print(key,len(used),correct,events,outcomes['fp'])
        results[str(key)]=outcomes
    print(results['all']['confusion'])
    return results


def validate():
    # Recovery of constant frequency and positive sweep rates after translation.
    t=np.arange(38400)/9600.
    def tone(f,r):
        return (np.sin(2*np.pi*(f*(t-2)+.5*r*(t-2)**2))*(abs(t-2)<.44)).astype('f')
    rng=np.random.default_rng(377)
    for pitch in [1240,1460,1600]:
        for slope in [225,450,675]:
            p=run((tone(pitch,slope)+rng.normal(size=len(t))).astype('f'))
            a=p['rise'][0]
            assert abs(a['speed']-slope)<=150
            assert abs(a['hz']-pitch-slope*(a['time']-2.))<25.
    wave=rng.normal(size=len(t)).astype('f')
    before=run(wave)
    assert run(-wave)==run(wave*2)==before
    refs=jread(ROOT/'cache/shape-references.json')
    x=list(refs.values())[::2]
    order=bind(x)
    for p in itertools.permutations(range(3)):
        assert tuple(p[i] for i in bind([x[j] for j in p]))==order


if __name__=='__main__':
    validate()
    evaluate(jread(ROOT/'cache/shape-dev.json'))
    if 'final' in sys.argv:
        inputs=[AR/(p+'.py') for p in ['check_shapes','fixtures','pattern','phase','probe','track','rules','verify']]
        freeze(AR/'shape.sha256',[*inputs,ROOT/'docs/arcs.md',ROOT/'docs/contours.md'])
        result=evaluate(all_synthetic(1))
        save(AR/'check.json',result)
        freeze(AR/'check.sha256',[AR/'check.json',AR/'shape.sha256'])
