"""Check fixed offsets with slack and monotone one-score recalibrations.

This verifier uses exact differences of the stored machine numbers. Full token
log probabilities refer to stored logit minus stored log normalizer.
"""
from fractions import Fraction
from pathlib import Path
import json
import runpy

base = runpy.run_path(str(Path(__file__).resolve().with_name('check.py')))
F,ROOT,require = (base[k] for k in ('F','ROOT','require'))
TESTS = ('bias_with_slack','logit','centered_logit','log_probability')


def inputs(bank):
    rows = base['examples'](bank)
    with (ROOT/'question/outputs.jsonl').open() as f:
        for row in map(json.loads,f):
            g,k,name,t = row['key']
            if k not in rows or name!=bank or t!='random':
                continue
            v = rows[k]
            v['logit'] = v['z']
            mid = sum(v['z'])/4
            c = Fraction.from_float(row['lognorm'])
            v['centered_logit'] = tuple(z-mid for z in v['z'])
            v['log_probability'] = tuple(z-c for z in v['z'])
    return rows


def eligible(x,y,target):
    return (x['condition']==y['condition'] and x[target]!=y[target]
            and x['files'].isdisjoint(y['files']))


def margin(x,y,target,mode):
    a,b = x[target],y[target]
    if mode=='bias_with_slack':
        # The sum is the difference between two alternative 2x2 assignments.
        return base['tension'](x,y,target)-Fraction(1,10)
    if mode not in TESTS:
        raise ValueError(mode)
    return min(y[mode][a]-x[mode][a],x[mode][b]-y[mode][b])


def bound(rows,target,mode,edges):
    used = set()
    gaps = []
    for i,j in edges:
        x,y = rows[i],rows[j]
        require(i!=j and i not in used and j not in used,'Repeated trial')
        require(eligible(x,y,target),'Incompatible pair')
        v = margin(x,y,target,mode)
        require(v>0,'Claimed inequality did not hold')
        gaps.append(v)
        used.update([i,j])
    cap = len(rows)-len(edges)
    value = sum(row['word']==row[target] for row in rows.values())
    return dict(n=len(rows),count=len(edges),ceiling=cap,word=value,above=value-cap,
                min_slack=float(min(gaps)))


def verify():
    base['verify']()
    links = json.loads((F/'robust-pairs.json').read_text())
    report = json.loads((F/'robust-bounds.json').read_text())
    for bank in base['BANKS']:
        rows = inputs(bank)
        for target in base['TARGETS']:
            for test in TESTS:
                z = bound(rows,target,test,links[bank][target][test])
                require(z==report[bank][target][test],'Changed count')
                print(bank,target,test,'at most',z['ceiling'],'observed',z['word'])


if __name__=='__main__':
    verify()
