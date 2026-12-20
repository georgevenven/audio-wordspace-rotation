"""Aggregate the already recorded attention, without using its text or any reference labels."""
from collections import defaultdict
import numpy as np
from scipy.sparse import csr_matrix

from develop import (ROOT, F, COMPLETE, FRAME, PILOT, GROUPS, N, I, LAG, check, jread, csvout,
                     freeze, save, file_for, corrected, bounds, unit, segment, evaluate)
from factors import interaction
from parse_states import ward


def attention_views(w):
    # Full probabilities, the transform used to find the most common state, and directional effects.
    a=np.tril(w)
    return dict(raw=a+np.tril(w,-1).T, lag=corrected(w), residual=interaction(w))


def representation(y):
    v=unit(y-y.mean(0))
    quiet_similarity=v@v.mean(0)
    return bounds(-quiet_similarity)


def pool(times,width=1):
    """Average each stage in continuous time, including the fraction of an intersected frame."""
    splits=np.array([np.linspace(t[0],t[1],width+1) for t in times]).reshape(-1,width+1)
    lo=splits[:,:-1].reshape(-1,1)
    hi=splits[:,1:].reshape(-1,1)
    overlap=np.maximum(np.minimum(hi,5*(I+1))-np.maximum(lo,5*I),0.)
    q=overlap/(hi-lo)
    np.testing.assert_allclose(q.sum(1),1.,atol=1.e-8,rtol=0)
    return csr_matrix(q)


def profile(z,times,width=1):
    if not times:
        return []
    patterns=np.asarray(pool(times,width)@z).reshape(len(times),-1)
    labels=ward(patterns)
    return [[int(a),int(b),s] for (a,b),s in zip(times,labels,strict=True)]


def parse(w,x,times,channel):
    sig=corrected(w)
    inferred=representation(sig)
    guesses={}
    for key,intervals in [('own',inferred),('energy',times)]:
        guesses[key]=profile(sig,intervals)
        guesses[key+'_three']=profile(sig,intervals,3)
        if key=='own':
            guesses[key+'_input']=profile(x,intervals)
    guesses['energy_residual']=profile(interaction(w),times)
    return {channel+'/'+k:v for k,v in guesses.items()}


def acoustic(x,times):
    x=x.astype(float)
    z=unit(x-x.mean(0))
    angles=corrected(z@z.T,False)
    ts=representation(angles)
    return dict(own=profile(angles,ts),own_input=profile(x,ts),energy=profile(angles,times),
                energy_three=profile(angles,times,3),ward=profile(x,times),
                ward_three=profile(x,times,3),level=profile(x,bounds(x.mean(1))))


def ratings(matrix,times):
    scores={}
    for n in (1,3):
        a=pool(times,n)
        val=np.asarray(a@(a@matrix).T).T
        for j in range(n):
            name='mean' if n==1 else 'thirds'
            scores[name]=scores.get(name,0)+val[j::n,j::n]/n
    return scores


def query(items,scores):
    """Whether the best previous event has the correct type. Evaluation only."""
    values=[]
    for i,(a,b,t) in enumerate(items):
        before=[j for j,(s,e,k) in enumerate(items[:i]) if e<=a+1.e-6]
        if len(before)<2:
            continue
        matches=np.array([items[j][2]==t for j in before],bool)
        if not matches.any() or matches.all():
            continue
        result=dict(order=i,possible=len(before),positive=int(matches.sum()),recent=int(matches[-1]),
                      chance=float(matches.mean()))
        for method,m in scores.items():
            row=m[i,before]
            top=row==row.max()
            result[method]=float(np.mean(matches[top]))
        values.append(result)
    return values


def analyze(w,x,times):
    records={}
    for g,a in zip(GROUPS,w,strict=True):
        records.update(parse(a,x,times,g))
    records.update({'input/'+k:v for k,v in acoustic(x,times).items()})
    return records


def retrieve(w,x,reference):
    x=x.astype(float)
    z=unit(x-x.mean(0))
    cos=z@z.T
    m=pool(reference)
    v=unit(m@x-x.mean(0))
    scores={'means':v@v.T}
    for key,a in [('input',cos),('input_lag',corrected(cos,False)),('input_residual',interaction(cos,False))]:
        scores.update({key+'_'+n:s for n,s in ratings(a,reference).items()})
    for g,a in zip(GROUPS,w,strict=True):
        for name,m in attention_views(a).items():
            for width,s in ratings(m,reference).items():
                scores[g+'_'+name+'_'+width]=s
    return query(reference,scores)


def development():
    check(F/'factors.sha256')
    check(ROOT/'song_groups/inputs.sha256')
    meta=jread(ROOT/'song_groups/design.json')['clips']
    truth=jread(PILOT/'details.json')
    output=[]
    look=[]
    metrics=defaultdict(list)
    for c in COMPLETE:
        x=np.load(FRAME)[c]
        frames=np.load(file_for(c,'bare'))['weights']
        times=meta[c]['bounds']
        r=truth[c]['ref']
        for name,p in analyze(frames,x,times).items():
            a=evaluate(p,r)[0]
            output.append(dict(clip=c,method=name,**a))
            metrics[name].append([a[k] for k in ('joint_f1','event_f1','repeat_f1')])
        search=retrieve(frames,x,r)
        look.extend(dict(clip=c,**v) for v in search)
        print(c,len(output),len(look))
    csvout(F/'parse-pilot.csv',output)
    csvout(F/'search-pilot.csv',look)
    for k,v in metrics.items():
        print(k,np.mean(v,axis=0).round(3))
    for key in list(look[0])[4:]:
        full=np.mean([e[key] for e in look])
        subset=np.mean([e[key] for e in look if not e['recent']])
        print(key,round(full,3),round(subset,3))
    freeze(F/'events.sha256',[F/'factors.sha256',F/'events.py',F/'parse-pilot.csv',F/'search-pilot.csv',
                 ROOT/'song_groups/inputs.sha256'])


if __name__=='__main__':
    development()
