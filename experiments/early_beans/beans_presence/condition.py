"""Exploratory question. Does accuracy persist beyond the first reference frequency?"""
from pathlib import Path
from collections import Counter,defaultdict
from math import comb
import re,json,csv
import numpy as np
ROOT=Path(__file__).resolve().parent

def conditional(rows,source,keys):
    cells=defaultdict(list)
    for r in rows:
        pairs=re.findall(r'([a-z ]+) (\d+)/',r['neural_input'])
        values=dict(source=r['source'],freq1=pairs[0][1] if pairs else 'silence',
                    freq2=pairs[1][1] if pairs else 'silence',family=pairs[0][0].strip() if pairs else 'silence')
        cells[tuple(values[k] for k in keys)].append(r)
    pmf=np.array([1.0])
    variable=0
    for cell in cells.values():
        n=len(cell)
        m=sum(int(r[source]) for r in cell)
        yes=sum(int(r['gold']) for r in cell)
        if 0<m<n and 0<yes<n:variable+=n
        dist=np.zeros(n+1)
        for tp in range(max(0,yes+m-n),min(m,yes)+1):
            dist[n-yes-m+2*tp]=comb(m,tp)*comb(n-m,yes-tp)/comb(n,yes)
        assert np.isclose(dist.sum(),1)
        pmf=np.convolve(pmf,dist)
    actual=sum(r[source]==r['gold'] for r in rows)
    mu=float(pmf@np.arange(len(pmf)))
    p=float(pmf[abs(np.arange(len(pmf))-mu)>=abs(actual-mu)-1e-9].sum())
    return dict(n=len(rows),cells=len(cells),varying_rows=variable,hits=actual,
               expected_if_conditional_independence=mu,p_two_sided=p)

if __name__=='__main__':
    records=list(csv.DictReader((ROOT/'predictions.csv').open()))
    data={}
    for task in sorted(set(r['task'] for r in records)):
        sub=[r for r in records if r['task']==task];report={}
        for keys in [('source',),('source','freq1'),('source','freq1','freq2'),('source','family')]:
            report['+'.join(keys)]=conditional(sub,'neural',keys)
        for name,k in [('top_ref_2khz',2000),('top_ref_5400hz',5400)]:
            guessed=[]
            for r in sub:
                f=re.findall(r'(\d+)/',r['neural_input'])
                yes=bool(f) and ((int(f[0])>=k)==(task=='bird-presence'))
                guessed.append(str(int(yes)))
            report[name]=dict(hits=sum(p==r['gold'] for p,r in zip(guessed,sub)),
                              agreement=sum(p==r['neural'] for p,r in zip(guessed,sub)))
        data[task]=report
        print(task)
        for k,v in report.items():print(k,v)
    (ROOT/'condition.json').write_text(json.dumps(data,indent=2)+'\n')
