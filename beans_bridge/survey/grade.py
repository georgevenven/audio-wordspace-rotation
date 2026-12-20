"""Score all additional BEANS-Zero tasks and report the masked and open controls."""
from assemble import *
from benchmark import score,detect_matrix
import pyarrow.parquet as pq
import csv
import time


def labels(locked):
    check(A/'locked.sha256')
    check(A/'release.sha256')
    assert os.environ['PYTHONHASHSEED']=='0'
    expected={k for group in locked.values() for k in group}
    assert len(expected)==sum(map(len,locked.values()))
    data={}
    for i,part in enumerate(jread(A/'origin.json')['shards']):
        file=SUBSET/str(i)/'labels.parquet'
        assert digest(file)==part['sealed']
        for row in pq.read_table(file,columns=['key','output']).to_pylist():
            assert row['key'] not in data and isinstance(row['output'],str)
            data[row['key']]=row['output']
    assert data.keys()==expected
    return data


def interval(x):
    return np.quantile(x,[.025,.975]).tolist()


def bootstrap(values,groups,mode,n=1999):
    # Resample exact-recording clusters together, using identical draws between arms.
    clusters,inverse=np.unique(groups,return_inverse=True)
    totals=np.zeros((len(clusters),values.shape[1]))
    np.add.at(totals,inverse,values)
    size=len(totals)
    rng=np.random.default_rng(1740)
    draws=[]
    for start in range(0,n,100):
        count=min(n-start,100)
        # Continuous weights retain rare classes in a macro F1 resample. A shared scale cancels.
        if mode=='f1':
            W=rng.exponential(size=(count,size))
        else:
            W=rng.multinomial(size,np.full(size,1/size),size=count)
        num,den=np.split(W@totals,2,axis=1)
        assert (den>0).all()
        v=num/den
        draws.append(v.mean(1))
    return np.concatenate(draws)


def extras(y,guess):
    actual=np.asarray(y)
    predicted=np.asarray(guess)
    right=predicted==actual
    out=dict(balanced=float(np.mean([right[actual==c].mean() for c in np.unique(actual)])))
    return out


def flight(y,guess):
    named=np.isin(y,list(ocean.ANIMALS))
    correct=np.asarray(y)==np.asarray(guess)
    background=np.array(y)=='non-mosquito'
    absent=np.array(guess)=='non-mosquito'
    detected=(~background)&(~absent)
    return dict(named_n=int(named.sum()),named_accuracy=float(correct[named].mean()) if named.any() else None,
        mosquito_f1=float(2*detected.sum()/max(1,(~background).sum()+(~absent).sum())),
        non_mosquito=int(background.sum()),predicted_background=int(absent.sum()))


def export(path,entries):
    with path.open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(entries[0]));out.writeheader();out.writerows(entries)


def evaluate_task(t,rows,data):
    ids=sorted(rows)
    truth=[data[k] for k in ids]
    meta=jread(A/(t+'.json'))
    assert set(ids)==set(meta)
    groups=[meta[k]['audio'] for k in ids]
    raw={m:[rows[k][m] for k in ids] for m in rows[ids[0]]}
    headline,secondary=COLUMNS[t]
    selected={headline,secondary,'other_'+headline}
    if t in SCIENTIFIC:selected.update(['masked_hierarchy','masked_lm','other_masked_lm'])
    refs=PAPERS[t]
    target=max(q for q in refs if q is not None)
    task=dict(n=len(ids),unique=len(set(groups)),labels=dict(Counter(truth)),v1=refs[0],v11=refs[1],
              target=target,main=headline,secondary=secondary,results={})
    decoded={};draws={}
    for m,guesses in raw.items():
        out,w=score(t,guesses,truth)
        decoded[m]=w
        if out['metric']=='accuracy':
            out.update(extras(truth,w))
            if t=='humbugdb':out.update(flight(truth,w))
        if m in selected:
            if out['metric']=='accuracy':
                values=np.column_stack((np.asarray(w)==np.asarray(truth),np.ones(len(w))))
            else:
                y=detect_matrix(truth,out['classes'])
                x=detect_matrix(w,out['classes'])
                values=np.concatenate([2*x*y,x+y],axis=1)
            draws[m]=bootstrap(values,groups,out['metric'])
            out['ci95']=interval(draws[m])
        out['comparison']='ahead' if round(out['official'],3)>target else 'behind' if round(out['official'],3)<target else 'tie'
        task['results'][m]=out
    for m,v in draws.items():
        task['results'][m]['main_minus_ci95']=interval(draws[headline]-v)
    if 'masked_lm' in draws:
        task['masked_minus_hierarchy_ci95']=interval(draws['masked_lm']-draws['masked_hierarchy'])
    # Preserve both raw and official-decoded outputs. No source names, locations or other metadata.
    entries=[dict(key=k,signal=groups[i],reference=truth[i],**{m:v[i] for m,v in raw.items()},
                 **{'scored_'+m:v[i] for m,v in decoded.items()}) for i,k in enumerate(ids)]
    folder=A/'reports';folder.mkdir(exist_ok=True)
    export(folder/(t+'.csv'),entries)
    main=task['results'][headline]
    print(t,len(rows),'main',round(main['official'],5),'raw',round(main['raw'],5),
           'second',round(task['results'][secondary]['official'],5),'paper',target,
           'masked',round(task['results']['masked_lm']['official'],5) if t in SCIENTIFIC else '-')
    return task


def overlap(tables):
    # Study waveform reuse only after the forecasts have been frozen. Do not assume one-to-one joins.
    result={}
    for level in LEVELS:
        grouped={}
        keys=['sci','tax','cmn']
        for fmt in keys:
            t=f'unseen-{level}-{fmt}'
            grouped[fmt]=defaultdict(list)
            path=A/'reports'/(t+'.csv')
            with path.open() as f:
                for r in csv.DictReader(f):grouped[fmt][r['signal']].append(r)
        shared=set.intersection(*(set(x) for x in grouped.values()))
        unique=set.union(*(set(x) for x in grouped.values()))
        report=dict(shared=len(shared),union=len(unique),n={k:len(v) for k,v in grouped.items()})
        strata=defaultdict(list)
        for signal_id in shared:
            sci={e['reference'] for e in grouped['sci'][signal_id]}
            if len(sci)!=1:
                tag='multiple'
            else:
                n=next(iter(sci))
                tag='both' if n in PI and n in BI else 'perch' if n in PI else 'birdnet' if n in BI else 'neither'
            strata[tag].append(signal_id)
        report['by_vocabulary']={}
        for tag,members in strata.items():
            p={}
            for fmt in keys:
                rows=[r for signal_hash in members for r in grouped[fmt][signal_hash]]
                rates={m:float(np.mean([r['reference']==r['scored_'+m] for r in rows]))
                       for m in ('open_perch','inventory','masked_lm','masked_hierarchy')}
                p[fmt]=dict(n=len(rows),**rates)
            report['by_vocabulary'][tag]=p
        result[level]=report
        print(level,'shared',len(shared),'of',len(unique),'distinct', {k:len(v) for k,v in strata.items()})
    return result


def main():
    check(A/'locked.sha256')
    locked=jread(A/'locked.json')
    gold=labels(locked)
    tasks={};table=[]
    for t in SCOPE:
        tasks[t]=r=evaluate_task(t,locked[t],gold)
        for name,q in r['results'].items():
            table.append(dict(task=t,metric=q['metric'],n=r['n'],unique=r['unique'],method=name,
                focus='main' if r['main']==name else 'secondary' if r['secondary']==name else 'additional',
                published=r['target'],v1=r['v1'],v11=r['v11'],official=q['official'],literal=q['raw'],
                remapped=q['changed'],comparison=q['comparison']))
    groups=overlap(tasks)
    dest=A/'scores.json'
    save(dest,dict(tasks=tasks,overlap=groups))
    export(A/'scores.csv',table)
    freeze(A/'scores.sha256',[A/'locked.sha256',dest,A/'scores.csv',Path(__file__),A/'benchmark.py',
                  *[A/'reports'/(k+'.csv') for k in tasks]])


if __name__=='__main__':main()
