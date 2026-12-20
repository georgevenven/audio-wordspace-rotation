"""Per-query and per-species many-way retrieval with reporting independent of answer availability."""
from listen import stored
from design import *
from place import prompt
from metrics import compare,csvout


def scores(rows):
    y=np.array([r['truth'] for r in rows])
    nn=np.array([r['nearest'] for r in rows])
    observed=nn>=0
    cohort=[r['group'] for r in rows]
    classes,ix=np.unique(cohort,return_inverse=True)
    cts=np.bincount(ix)
    out=dict(n=len(rows),classes=len(classes),abstain=int((~observed).sum()),seen=sum(r['exposure'] for r in rows),
             median_norm=float(np.median([r['norm'] for r in rows if r['nearest']>=0])))
    pred={m:np.array([r[m] for r in rows]) for m in [*ARMS,'nearest']}
    free={m:np.array([r[m+'_free'] for r in rows]) for m in ARMS}
    for target,values,mode in [(y,pred,'accuracy'),(nn,pred,'agreement'),(y,free,'unrestricted'),(nn,free,'free_agreement')]:
        correct={k:(v==target)&observed for k,v in values.items()}
        table=compare(correct,'rigid',cohort)
        out[mode]=table
        for k,hits in correct.items():
            means=np.bincount(ix,weights=hits)/cts
            table[k]['macro']=float(means.mean())
            table[k]['valid']=int((values[k]>=0).sum())
            if k in ARMS:table[k]['mean_mass']=float(np.mean([r[k+'_mass'] for r in rows]))
        if mode in ['accuracy','agreement']:
            print(mode,{k:round(v['score'],4) for k,v in table.items()},'rigid gain',table['random']['diff_ci95'])
    return out


def main():
    for f in ['output','labels','audit']:check(F/(f+'.sha256'))
    shots=stored()
    truth=jread(F/'sealed.json')
    check_data=jread(F/'audit.json')['rows']
    assert shots.keys()==truth.keys()==check_data.keys()
    report={};all_rows=[]
    for n in LENGTHS:
        rows=[]
        for k,a in check_data.items():
            if a['n']!=n:continue
            rec=shots[k]
            assert a['missing']==rec['missing'] and rec['n']==n
            row=dict(id=k,n=n,**truth[k],nearest=a.get('nearest',-1),gap=a.get('gap',0.),norm=a.get('norm',0.))
            for method in ARMS:
                if rec['missing']:
                    value=-1;free=-1;mass=0.
                else:
                    p=rec['arms'][method]
                    assert p['slots']==a['signals'][method] and p['template']==H(prompt(n)[0])
                    assert len(p['logits'])==n and np.isfinite(p['logits']).all() and 0<=p['mass']<=1+1e-7
                    value=int(np.argmax(p['logits']))
                    free=p['free']
                    if free>=0:assert free==value
                    mass=p['mass']
                row[method]=value;row[method+'_free']=free;row[method+'_mass']=mass
            rows.append(row)
        print(n,'alternatives',len(rows),'questions')
        result=report[n]=scores(rows)
        if 0<result['seen']<len(rows):
            result['excluding_overlap']=scores([r for r in rows if not r['exposure']])
        result['by_gap']=[]
        measured=[i for i,r in enumerate(rows) if r['nearest']>=0]
        groups=np.array_split(sorted(measured,key=lambda i:rows[i]['gap']),4)
        for group in groups:
            d=[rows[i] for i in group]
            result['by_gap'].append(dict(n=len(d),gap_bounds=[d[0]['gap'],d[-1]['gap']],
                agreement={k:float(np.mean([v[k]==v['nearest'] for v in d])) for k in ARMS}))
        if n==4:
            for x in rows:assert 0<=x['truth']<4
        all_rows.extend(rows)
    save(F/'scores.json',report);csvout(F/'scored.csv',all_rows)
    freeze(F/'scores.sha256',[F/'scores.json',F/'scored.csv',F/'output.sha256',F/'labels.sha256',
            F/'audit.sha256',ROOT/'metrics.py',Path(__file__)])


if __name__=='__main__':main()
