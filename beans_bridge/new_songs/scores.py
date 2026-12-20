"""Join sealed predictions to the human reference for the first time."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

from common import ROOT,check,freeze,hashfile,jread,save
from metrics import csvout
from decisions import F,FREE,OTHERS,METHODS,dataset
from evaluation import paired,motif_checks,f1


def truth():
    check(F/'calls.sha256')
    check(F/'attention.sha256')
    check(F/'grade-plan.sha256')
    from songmae_lab import presets
    from songmae_lab.annotations import load_annotations,recording_stem,gt_units
    docs={}
    clips=dataset()
    seen={}
    for k in ['zf','bf','canary']:
        file=presets.DEFAULT_ANNOTATIONS_DIR/presets.SPECIES[k].annotations
        wanted={d['name']:c for c,d in clips.items() if d['dataset']==k}
        seen[k]=hashfile(file)
        for row in load_annotations(file)['recordings']:
            name=recording_stem(row)
            if name not in wanted:
                continue
            c=wanted[name]
            assert c not in docs and row['recording']['bird_id']==clips[c]['bird']
            raw=[u for r in row.get('detected_events',[]) for u in r.get('units',[])]
            units=sorted((a*1000,b*1000,t) for a,b,t in gt_units(row) if a<b)
            overlaps=sum(int(a<d-1.e-6) for (_,d,_),(a,_,_) in zip(units,units[1:]))
            docs[c]=dict(bird=clips[c]['bird'],dataset=k,ref=units,overlaps=overlaps,
                     earlier=sum(u['onset_ms']<0<u['offset_ms'] for u in raw),
                     outside=sum(not 0<=u['onset_ms']<5000 for u in raw),
                     nonpositive=sum(0<=u['onset_ms']<5000 and u['offset_ms']<=u['onset_ms'] for u in raw))
    assert set(docs)==set(clips)
    p=F/'reference.json'
    package=dict(sources=seen,clips={c:docs[c] for c in clips})
    save(p,package,True)
    freeze(F/'reference.sha256',[F/'calls.sha256',F/'attention.sha256',p])
    return docs


def temporal(p,r):
    a=np.asarray([v[:2] for v in p],float).reshape(-1,2)
    b=np.asarray([v[:2] for v in r],float).reshape(-1,2)
    delta=np.abs(a[:,None]-b[None,:])
    join=np.minimum(a[:,None,1],b[:,1])-np.maximum(a[:,None,0],b[:,0])
    total=np.maximum(a[:,None,1],b[:,1])-np.minimum(a[:,None,0],b[:,0])
    def solve(yes):
        rows,cols=linear_sum_assignment(yes*(len(p)+len(r)+1+np.maximum(join/total,0)),maximize=True)
        return {int(i):int(j) for i,j in zip(rows,cols,strict=True) if yes[i,j]}
    return solve(2*join>total),{t:len(solve((delta<=t).all(axis=2))) for t in (20,50)}


def name_match(hits,p,r):
    def index(items):
        d={}
        return [d.setdefault(v[2],len(d)) for v in items],len(d)
    left,n=index(p)
    right,m=index(r)
    table=np.zeros((n,m),int)
    for i,j in hits.items():
        table[left[i],right[j]]+=1
    pairs=dict(zip(*linear_sum_assignment(table,maximize=True)))
    return {i:j for i,j in hits.items() if pairs.get(left[i])==right[j]}


def occupied(r):
    grid=np.arange(1000)*5+2.5
    truth=np.zeros(len(grid),bool)
    for a,b,_ in r:
        truth|=(grid>=a)&(grid<b)
    return truth


def judge(method,obj,info):
    p=obj['units']
    r=info['ref']
    n=obj['proposals']
    assert n>=len(p)
    h,timing=temporal(p,r)
    good=name_match(h,p,r)
    if not info['overlaps']:
        a,b,t,_=paired(p,r)
        assert a==h and len(good)==len(b) and t==timing
    ari=float(adjusted_rand_score([p[i][2] for i in h],[r[j][2] for j in h.values()])) if len(h)>1 else None
    voice,est=occupied(r),occupied(p)
    over=est|voice
    both=est&voice
    strict=bool(obj['ended'] and not obj['bad'])
    score=f1(len(good),n,len(r))
    expand=None
    if 'expanded' in obj:
        x=obj['expanded']
        expand=f1(len(name_match(temporal(x,r)[0],x,r)),len(x),len(r))
    raw=list(k for s,e,z in p for k in (s,e))
    row=dict(n_units=len(p),proposals=n,n_ref=len(r),types=len(set(t for _,_,t in p)),
            human_types=len(set(t for _,_,t in r)),typed=len(good),timed=len(h),
            joint_f1=score,event_f1=f1(len(h),n,len(r)),ari=ari,
            covered_joint=f1(len(good),len(p),len(r)),f1_20=f1(timing[20],n,len(r)),
            voiced_iou=float(both.sum()/over.sum()) if over.any() else 1.,
            silent_iou=float((~over).sum()/(~both).sum()) if not both.all() else 1.,
            strict=strict,strict_joint=score if strict else 0.,extended_joint=expand,
            errors=len(obj['bad']),cut=int(not obj['ended']),complete=int(len(p)==n),endpoints=len(raw),
            grid=sum(k%100==0 for k in raw),exhausted=sum(z[1]=='format' and len(z[2].split())>1 and
                z[2].split()[-1].isupper() and len(z[2].split()[-1])>=2 for z in obj['bad']),
            **motif_checks(p,r,good,obj.get('motif')))
    return row


def random_scores(c,reference,entry,times,b=9999):
    r=reference['ref']
    types=entry['labels']
    p=[[*t,k] for t,k in zip(times,types,strict=True)]
    matches=temporal(p,r)[0]
    if not matches:
        return np.zeros(b) if len(r)+len(p) else np.ones(b)
    tag={v:i for i,v in enumerate(sorted(set(types)-{None}))}
    codes=np.array([tag.get(k,len(tag)) for k in types])
    a,labels=np.unique([r[j][2] for j in matches.values()],return_inverse=True)
    n=len(tag)+1
    rng=np.random.default_rng(int(H('unseen-place-v1/'+c)[:16],16))
    ids=np.array(list(matches))
    perms=rng.permuted(np.broadcast_to(codes,(b,len(codes))),axis=1)[:,ids]
    output=np.empty(b)
    for j,values in enumerate(perms):
        table=np.bincount(labels*n+values,minlength=n*len(a)).reshape(len(a),n)[:,:-1]
        idx=linear_sum_assignment(table,maximize=True)
        output[j]=f1(int(table[idx].sum()),len(p),len(r))
    return output


def main():
    refs=truth()
    calls=jread(F/'calls.json')
    inputs=jread(F/'representations.json')
    results=[]
    null=[]
    for c,rows in calls.items():
        t=refs[c]
        for method in METHODS:
            row=judge(method,rows[method],t)
            results.append(dict(clip=c,bird=t['bird'],species=t['dataset'],method=method,**row))
        null.append(random_scores(c,t,rows['primary'],inputs[c]['timing']['energy']))
        print(c,len(t['ref']),'events, overlapping pairs',t['overlaps'])
    csvout(F/'by-clip.csv',results)
    p=F/'grades.json'
    save(p,results,True)
    q=F/'order-null.npy'
    y=np.mean(null,axis=0)
    if q.exists():
        np.testing.assert_array_equal(y,np.load(q))
    else:
        np.save(q,y)
    freeze(F/'grades.sha256',[F/'reference.sha256',F/'by-clip.csv',p,q])


if __name__=='__main__':
    main()
