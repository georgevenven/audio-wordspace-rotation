"""Represent identical evidence with different punctuation and numeric scales."""
from common import *
import sys
from choices import freeze_jobs,task,render
from token_check import Vocabulary
import numpy as np

FOLDER=ROOT/'digits'
BASE=ROOT/'numbers'
ABC='ABCD'
FORMATS=['signed','positive','shift','plain','pad','commas','spaces','coarse']


def alternatives(integers):
    assert len(integers)==4 and min(integers)>=0 and max(integers)<=2000000
    for mode,fmt in [
        ('signed',lambda n:f'{(n-1000000)/1.e6:+.6f}'),
        ('positive',lambda n:f'{n}'),
        ('shift',lambda n:f'{n/1.e6:.6f}'),
        ('plain',lambda n:f'{(n-1000000)/1.e6:.6f}'),
        ('pad',lambda n:f'{n:07d}'),
        ('commas',lambda n:f'{n:,}'),
        ('spaces',lambda n:' '.join(str(n))),
        ('coarse',lambda n:f'{n/1.e6:.3f}')]:
        values=[fmt(q) for q in integers]
        parsed=[float(n.replace(' ','').replace(',','')) for n in values]
        yield mode,values,int(np.argmax(parsed)),parsed.count(max(parsed))>1


def synthetic():
    # Independent random draws, with one or two values past the digit-length boundary.
    rng=np.random.default_rng(90019)
    for j in range(128):
        n=j%2+1
        values=rng.choice(999999,size=4,replace=False)+1
        values[:n]+=1000000
        values=values[rng.permutation(4)]
        for shift in range(4):
            yield 'synthetic',str(j)+'-'+str(shift),np.roll(values,shift).tolist()


def generate():
    rows=jread(BASE/'readings.json')
    jobs=jread(BASE/'questions/jobs.json')
    for k,r in rows.items():
        raw=jobs[r['arms']['positive']['key']]['prompt']
        yield r['domain'],k,[int(line.split()[-1]) for line in raw.splitlines()[1:]]
    yield from synthetic()


def prepare():
    for file in [BASE/'questions/inputs.sha256',BASE/'questions/answers.sha256']:check(file)
    rows=jread(BASE/'readings.json')
    original=jread(BASE/'questions/jobs.json')
    message=next(j['prompt'].splitlines()[0] for j in original.values() if j['prompt'].startswith('Which of'))
    runs={};summary={}
    mismatches=Counter()
    with Vocabulary() as v:
        baseline=len(v.toks(render(message+'\n')))
        for g,k,values in generate():
            record=dict(domain=g,winner=int(np.argmax(values)),nlarge=sum(q>=1000000 for q in values),
                        arms={})
            for name,numbers,top,tied in alternatives(values):
                key=rank('digits',k+name)
                prompt=message+'\n'+'\n'.join(a+'  '+b for a,b in zip(ABC,numbers,strict=True))
                job=task(prompt)
                assert key not in runs
                runs[key]=job
                if name in ('signed','positive') and g!='synthetic':
                    assert job==original[rows[k]['arms'][name]['key']]
                total=len(v.toks(render(prompt)))
                record['arms'][name]=dict(key=key,top=top,tied=tied,tokens=total-baseline)
                if top!=record['winner']:mismatches[name]+=1
                if not summary:
                    print(name,numbers,[[v.piece(t).decode() for t in v.toks(u,False)] for u in numbers])
            assert list(record['arms'])==FORMATS
            summary[k]=record
    assert len(runs)==(640+512)*8
    print('maxima changed',dict(mismatches))
    assert not any(q!='coarse' for q in mismatches)
    save(FOLDER/'trials.json',summary,True)
    freeze_jobs(FOLDER/'jobs',runs,['digits/tests.py','digits/measure.py','digits/trials.json',
          'numbers/questions/inputs.sha256','docs/digits.md','bridge/fresh.py'])


if __name__=='__main__':prepare()
