"""Turn anonymous classifications into fixed predictions without opening benchmark answers."""
from pathlib import Path
from hashlib import sha256
import json,re,sys,csv
import numpy as np
ROOT=Path(__file__).resolve().parent
GAP=ROOT.parent/'beans_gap'
TASKS=['bird-presence','amphibian-presence','insect-presence','mammal-presence']
def read(p):return json.loads(p.read_text())
def check_hash(filename):
    for row in (ROOT/filename).read_text().splitlines():
        d,p=row.split('  ',1)
        if sha256((ROOT/p).read_bytes()).hexdigest()!=d:raise ValueError(p+' has changed')
def normalize(a):
    assert np.isfinite(a).all() and (a>=0).all() and (a.sum(1)>0).all()
    return a/a.sum(1,keepdims=True)
def decode(tag,n):
    lines=(ROOT/'responses'/(tag+'.txt')).read_text().splitlines()
    vals=[]
    for line in lines:
        if not line.strip() or line.strip().startswith('```'): continue
        numbers=[int(s) for s in re.findall(r'\d+',line)]
        assert len(numbers)==5 and numbers[0]==len(vals)+1 and max(numbers[1:])<=100, (tag,line)
        vals.append(numbers[1:])
    assert len(vals)==n,(tag,len(vals))
    a=np.asarray(vals,float)
    print(tag,'rows',n,'sums off 100',np.count_nonzero(a.sum(1)!=100))
    return normalize(a)
def propagate(nb,groups):
    start=np.eye(27)[groups];out=start
    for i in range(3):out=out[nb].mean(axis=1)
    assert np.max(np.abs(out.sum(axis=1)-1))<1e-10
    return start,out
def system(k,assign,measures):
    z=np.load(ROOT/(k+'_graph.npz'))
    p=z['paths'];nb=z['neighbors'];labels=z['group']
    groups=read(ROOT/(k+'_groups.json'))
    raw,W=propagate(nb,labels)
    reps=[r for g in groups for r in g['reps']]
    grouped={};individual={}
    for tag,r in assign.items():
        if r['encoding']!=k:continue
        if r['grouped']:
            assert reps==r['clips']
            grouped=decode(tag,27)
        else:
            assert set(reps)==set(r['clips'])
            bykey=dict(zip(r['clips'],decode(tag,81),strict=True))
            individual=np.stack([bykey[q] for q in reps]).reshape(27,3,4).mean(1)
    pitch=np.array([measures[r]['stats'][1]>=2000 for r in reps],float).reshape(27,3).mean(1)
    H=np.stack([pitch,1-pitch],axis=1)
    methods={'group':W@grouped,'single':W@individual,'raw_group':raw@grouped,'raw_single':raw@individual,'pitch':W@H}
    trial=np.array([bykey[q] for q in reps]).reshape(27,3,4)
    np.savez(ROOT/(k+'_readout.npz'),paths=p,W=W,groups=labels,reps=reps,grouped=grouped,individual=individual,ratings=trial,pitch_seeds=H,**methods)
    return {s:{name:values[j] for name,values in methods.items()} for j,s in enumerate(p)}
def main():
    check_hash('locked.sha256');check_hash('responses.sha256')
    assignments=read(ROOT/'assignment.json')
    measures=read(ROOT/'measurements.json')
    systems={k:system(k,assignments,measures) for k in ['perch','song']}
    assert set(systems['perch'])==set(systems['song'])
    shown=set(measures)
    assert len(shown)==159
    # Task membership is read only after every per-file distribution is frozen.
    manifest=read(GAP/'four/manifest.json')
    assert len(manifest)==4940
    rows=[]
    for t,task in enumerate(TASKS):
        part=[q for q in manifest if q['task']==task]
        group=[]
        for q in part:
            name=q['path'];valid=name in systems['perch']
            row=dict(**q,shown=int(name in shown),silent=int(not valid))
            for k,dist in systems.items():
                for v in ['group','single','raw_group','raw_single']+(['pitch'] if t<2 else []):
                    prefix=k+'_'+v
                    row[prefix]=int(valid and np.argmax(dist[name][v])==t)
                    row[prefix+'_score']=float(dist[name][v][t]) if valid else 0.0
            group.append(row)
        for k in systems:
            for v in ['group','single']+(['pitch'] if t<2 else []):
                prefix=k+'_'+v
                order=sorted(range(len(group)),key=lambda j:(-group[j][prefix+'_score'],sha256(group[j]['id'].encode()).hexdigest()))
                pos=set(order[:len(group)//2])
                for j,r in enumerate(group):r[prefix+'_rank']=int(j in pos)
        rows.extend(group)
    assert len(rows)==4940 and sum(r['silent'] for r in rows)>=2
    with (ROOT/'blind.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
