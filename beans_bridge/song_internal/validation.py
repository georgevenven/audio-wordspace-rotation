"""A secondary study on the 90 fresh recordings. No label needed for any parse."""
from collections import defaultdict
import sys
import numpy as np

from common import ROOT,H,jread,save,check,freeze,hashfile
from events import (F,PILOT,COMPLETE,FRAME,GROUPS,
                    csvout,ratings,profile,parse,unit,acoustic,pool,file_for,query)

sys.path.insert(0,str(ROOT/'new_songs'))
from select_audio import CACHE,F as NEW,dataset,load
from attend import MODES,LOCATION,LOWER
from rotation import shuffle
from summaries import compare,pair
from scores import judge

VIEW='full/selected/thirds'
others=('chance','recent','input/thirds','input/means','input/mean','centered/thirds',
        'full/selected/mean','full/matched/thirds','full/random/thirds','full/mass/thirds',
        'random/selected/thirds','permuted/selected/thirds')


def matrices(c,receipts):
    for arm in MODES:
        key=c+'-'+arm
        path=LOCATION/(key+'.npy')
        assert hashfile(path)==receipts[key]['sha']
        w=np.zeros((4,1000,1000),dtype=np.float32)
        w[:,LOWER[0],LOWER[1]]=np.load(path)
        yield arm,w


def make_parses(c,mats,x,times):
    out={}
    for arm,w in mats:
        y=x[shuffle(c)] if arm=='permuted' else x
        for g,z in zip(GROUPS,w,strict=True):
            if g=='selected' or arm=='full':
                out.update(parse(z,y,times,arm+'/'+g))
        if arm in ('full','permuted'):
            key='input' if arm=='full' else 'shuffle_input'
            out.update({key+'/'+k:v for k,v in acoustic(y,times).items()})
    return out


def predict():
    deps=[F/'validation.sha256',NEW/'calls.sha256',NEW/'attention.sha256']
    for p in deps:
        check(p)
    calls=jread(NEW/'calls.json')
    geometry=jread(NEW/'representations.json')
    observations=jread(NEW/'attention.json')
    target=F/'units.json'
    out=jread(target) if target.exists() else {}
    for c in dataset():
        if c in out:
            continue
        assert not (NEW/'reference.json').exists()
        times=geometry[c]['timing']['energy']
        out[c]=make_parses(c,matrices(c,observations),load(c),times)
        previous=calls[c]['ward']['units']
        assert previous==out[c]['input/ward'],c
        save(target,out,True)
        print(c,len(out),len(out[c]))
    assert len(out)==90 and all(list(d)==list(out['Z01']) for d in out.values())
    freeze(F/'units.sha256',[target,*deps])


def disjoint(ref):
    drop=set()
    for i,(a,b,_) in enumerate(ref):
        for j in range(i+1,len(ref)):
            if ref[j][0]>=b-1.e-6:
                break
            drop.update((i,j))
    return [t for i,t in enumerate(ref) if i not in drop],len(drop)


def tables(c,mats,x,take,times):
    out={}
    for arm,w in mats:
        for g,a in zip(GROUPS,w,strict=True):
            for name,s in ratings(a,times).items():
                out[arm+'/'+g+'/'+name]=s
    x=x.astype(float)
    for arm,z in [('input',x-x[take].mean(0)),('centered',x-x.mean(0)),('scrambled',x[shuffle(c)]-x[take].mean(0))]:
        q=unit(z)
        for name,s in ratings(q@q.T,times).items():
            out[arm+'/'+name]=s
        v=unit(pool(times)@z)
        out[arm+'/means']=v@v.T
    return out


def close_ratios(v,times,maps):
    i=v['order']
    a,b,t=times[i]
    pos=[j for j in range(i) if times[j][2]==t]
    neg=[j for j in range(i) if times[j][2]!=t]
    d,j,k=min((abs(times[p][0]-times[q][0]),p,q) for p in pos for q in neg)
    if d>100:
        return None
    def credit(x,y):
        return float(x>y)+.5*float(x==y)
    r={n:credit(m[i,j],m[i,k]) for n,m in maps.items()}
    return dict(order=i,positive=j,negative=k,gap=d,recent=float(j>k),chance=.5,**r)


def search(c,mats,x,take,ref):
    times,dropped=disjoint(ref)
    if not times:
        return [],[],dropped
    maps=tables(c,mats,x,take,times)
    items=query(times,maps)
    restricted=[v for row in items if (v:=close_ratios(row,times,maps)) is not None]
    return items,restricted,dropped


def summarize(rows,meta,fields,baseline,comparisons):
    by_clip=defaultdict(list)
    for r in rows:
        by_clip[r['clip']].append(r)
    def look(k):
        return {c:float(np.mean([v[k] for v in a])) for c,a in by_clip.items()}
    means={}
    for k in fields:
        data=look(k)
        values=list(data.values())
        groups=defaultdict(list)
        for c,d in data.items():
            groups[meta[c]['dataset'],meta[c]['bird']].append(d)
        species=defaultdict(list)
        for (sp,b),g in groups.items():
            species[sp].append(float(np.mean(g)))
        hits=float(sum(r[k] for r in rows))
        means[k]=dict(hits=hits,pooled=hits/len(rows),clips=float(np.mean(values)),
                   species={s:float(np.mean(v)) for s,v in species.items()},
                   stratified=float(np.mean([np.mean(g) for g in species.values()])))
    tests={a:compare(pair(look(baseline),look(a)),meta) for a in comparisons}
    return dict(n=len(rows),clips=len(by_clip),birds=len(groups),
             species={s:sum(meta[r['clip']]['dataset']==s for r in rows) for s in species},
             means=means,comparisons=tests,baseline=baseline)


def report():
    deps=[F/'units.sha256',NEW/'grades.sha256',NEW/'attention.sha256',NEW/'grade-audit.sha256']
    for p in deps:
        check(p)
    refs=jread(NEW/'reference.json')['clips']
    meta=dataset()
    stamps=jread(NEW/'representations.json')
    obs=jread(NEW/'attention.json')
    preds=jread(F/'units.json')
    measures=[]
    allq=[]
    near=[]
    missing={}
    for c,t in refs.items():
        for name,p in preds[c].items():
            raw=judge(name,dict(units=p,proposals=len(p),ended=True,bad=[]),t)
            measures.append(dict(clip=c,method=name,**raw))
        queries,close,missing[c]=search(c,matrices(c,obs),load(c),stamps[c]['geometry']['anchors'],t['ref'])
        allq.extend(dict(clip=c,**v) for v in queries)
        near.extend(dict(clip=c,**v) for v in close)
        print(c,len(measures),len(allq),len(near),missing[c])
    result=dict(excluded=missing)
    fields=['chance','recent']+[key for key in allq[0] if '/' in key]
    for key,rows in [('eligible',allq),('separated',[r for r in allq if r['recent']==0]),('near',near)]:
        a=summarize(rows,meta,fields,VIEW,others)
        result[key]=a
        print(key,a['n'],a['birds'],a['species'],{n:round(a['means'][n]['pooled'],4) for n in (VIEW,*others)})
    for value in ('joint_f1','event_f1','repeat_f1'):
        by_clip=defaultdict(dict)
        for r in measures:
            by_clip[r['clip']][r['method']]=r[value]
        table=[dict(clip=c,**row) for c,row in by_clip.items()]
        full=summarize(table,meta,list(by_clip['Z01']),'input/ward_three',
             ['full/selected/own_three','full/selected/energy_residual','full/selected/energy_three','input/ward'])
        result[value]=full
        print(value,{k:round(v['clips'],4) for k,v in full['means'].items()
                if k.startswith(('full/selected','input/','permuted/selected/own'))})
    paths=[F/'graded.csv',F/'search.csv',F/'close.csv',F/'summary.json']
    for p,table in zip(paths[:3],[measures,allq,near],strict=True):
        csvout(p,table)
    save(paths[3],result)
    freeze(F/'outcomes.sha256',[*deps,*paths])


def plan():
    deps=[F/'events.sha256',NEW/'grade-plan.sha256',NEW/'grade-launcher.sha256',NEW/'prompts.sha256',
          F/'validation.py',ROOT/'docs/song-events.md']
    for p in deps[:4]:
        check(p)
    assert not (NEW/'reference.json').exists()
    source=jread(PILOT/'details.json')
    clips=jread(ROOT/'song_groups/design.json')['clips']
    z=np.load(FRAME)
    selection=jread(PILOT/'rotations.json')
    trial=[]
    for c in COMPLETE:
        raw=np.load(file_for(c,'bare'))['weights']
        refs=source[c]['ref']
        times=clips[c]['bounds']
        x=z[c]
        if c=='Z1':
            outputs=make_parses(c,[('full',raw)],x,times)
            assert len(outputs)==31
            for name,p in outputs.items():
                judge(name,dict(units=p,proposals=len(p),ended=True,bad=[]),dict(ref=refs,overlaps=0))
        a,d,lost=search(c,[('full',raw)],x,selection[c]['anchors'],refs)
        assert not lost
        trial.extend(a)
    assert len(trial)==276 and sum(v[VIEW] for v in trial)==263
    assert sum(v['centered/thirds'] for v in trial)==273
    assert sum(v[VIEW] for v in trial if not v['recent'])==46
    assert disjoint([(0,11,0),(10,22,1),(25,30,2)])==([(25,30,2)],2)
    freeze(F/'validation.sha256',deps)
    print('Recovered 263/276, 46/58 nonadjacent, exact 12-song regression checks.')


if __name__=='__main__':
    {'plan':plan,'predict':predict,'report':report}[sys.argv[1]]()
