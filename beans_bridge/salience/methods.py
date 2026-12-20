"""Counterfactual relative matching within one given few-shot episode."""
from filterbank import *
from functools import lru_cache
from itertools import combinations
NETWORKS=['Perch','Dasheng','AVES']
SIZES={'gibbon':3,'dcase':4}
LETTERS='ABCD'
def norm(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-9)
def key(p):return Path(p).stem
def normalize():
    for name in NETWORKS:check(FOCUS/(name+'.sha256'))
    check(FOCUS/'matched.sha256')
    check(FOCUS/'contours.sha256')
@lru_cache(maxsize=4)
def verify_set(name):
    return jread(FOCUS/(name+'.json'))
@lru_cache(maxsize=650)
def representation(f):
    enc={}
    for name in NETWORKS:
        src=DEST/name/(f+'.npy')
        assert hashfile(src)==verify_set(name)[f]
        states=np.load(src).astype('f')
        if states.ndim==3:states=states[:,None]
        n,l,frames,d=states.shape
        # One vector for a whole view, and a separate local texture code.
        v=norm(states.mean(2))
        std=norm(states.std(2))
        # Directional difference from the counterfactual environment.
        removed=norm(v[0]-v[2])
        q=[*v[:3],removed,norm(v[1]-v[2])]
        if n>3:q.append(v[3])
        enc[name]=np.stack(q),std
    return enc

def compare(files):
    items=[representation(f) for f in files]
    views={}
    for name in NETWORKS:
        y=np.stack([v[name][0] for v in items])
        z=np.stack([v[name][1] for v in items])
        sim=np.einsum('ivld,jvld->vij',y,y)/y.shape[2]
        texture=np.einsum('ivld,jvld->vij',z,z)/z.shape[2]
        sim[:3]=.85*sim[:3]+.15*texture[:3]
        if len(sim)>5:sim[5]=.85*sim[5]+.15*texture[3]
        views[name]=sim
    return np.stack(list(views.values()),axis=0)

def grade(sim,n):
    # Encoder x view x clip x clip. The last clip is the query.
    k=sim.shape[-1]-1
    d=np.log(np.maximum(.0005,1.-sim))
    rel=d[:,:,:n,:n]
    other=rel[:,:,~np.eye(n,dtype=bool)].reshape(*rel.shape[:2],n,n-1)
    cohort=np.mean(other,axis=(-2,-1))[...,None]
    s=np.maximum(.12,np.std(other,axis=(-2,-1))[...,None])
    center=.73*cohort+.27*other.mean(-1)
    test=d[:,:,:n,-1]
    z=(center-test)/s
    if k>n:
        # A provided negative allows a second comparison with each candidate.
        bg=d[:,:,:n,n]
        gain=(bg-test)/s
        gap=(d[:,:,n,-1,None]-test)/s
        z=.65*z+.25*gain+.10*gap
    rank=(z-z.mean(-1,keepdims=True))/np.maximum(.65,z.std(-1,keepdims=True))
    return np.clip(.75*z+.25*rank,-3,4)

def band_vector(d):
    return np.array([d['duration']/1.5,np.sqrt(d['parallel']/.40),np.log(1+d['events'])*.48,
        d['rise'],d['flat']*.70,d['spread']/170,(d['center']-1500)/220,d['strength']/21.])
def ridge_distance(clips,observations):
    a=[observations[k] for k in clips[:3]+[clips[-1]]]
    features=np.stack([band_vector(d) for d in a])
    diff=np.linalg.norm(features[:3]-features[-1],axis=1)
    q=a[-1]
    valid=q['duration']>=.16 and 1080<=q['center']<=1820
    return diff,valid

def set_of(mask):return ''.join(LETTERS[i] for i in np.flatnonzero(mask)) or '-'
def vote(x):return set_of(x>=.75)
def result(row,t,curves):
    files=list(map(key,row['paths']))
    n=SIZES[t]
    x=grade(compare(files),n)
    members=['original','focused','stationary','change','focus_change']+(['narrow'] if n==3 else [])
    assert x.shape==(3,len(members),n)
    raw={m:x[:,j].mean(0) for j,m in enumerate(members)}
    raw['ensemble']=x[:,[0,1,3,4]].mean((0,1))
    for i,m in enumerate(NETWORKS):raw[m]=x[i,[0,1,3,4]].mean(0)
    preds={m:vote(v) for m,v in raw.items()}
    # A single-best match is meaningful only when a credible match exists.
    preds['top_with_reject']=LETTERS[int(raw['ensemble'].argmax())] if raw['ensemble'].max()>=.75 else '-'
    if t=='gibbon':
        distance,active=ridge_distance(files,curves)
        best=int(distance.argmin())
        preds['profile']=LETTERS[best] if active else '-'
        preds['profile_recall']=set_of(distance<=distance.min()+.34) if active else '-'
        profile=-distance
        profile-=profile.mean()
        combined=profile+.30*raw['narrow']+.2*raw['ensemble']
        preds['combination']=LETTERS[int(combined.argmax())] if active else '-'
        preds['combination_recall']=set_of(combined>=combined.max()-.32) if active else '-'
        raw['profile_distance']=distance
    return dict(preds=preds,scores={k:v.round(5).tolist() for k,v in raw.items()},
        features=x.round(5).tolist(),views=members)
def main():
    normalize()
    curves=jread(FOCUS/'matched.json')
    output={}
    for t in TYPES:
        data=jread(D/(T4[t]+'.json'))
        scores={r['id']:result(r,t,curves) for r in data}
        output[t]=scores
        print(t,len(scores),'number predicting empty',{
            k:sum(v['preds'][k]=='-' for v in scores.values()) for k in next(iter(scores.values()))['preds']})
        representation.cache_clear()
    dest=FOCUS/'evidence.json'
    if dest.exists():assert jread(dest)==output
    else:save(dest,output,True)
    freeze(FOCUS/'evidence.sha256',[dest,Path(__file__),FOCUS/'matched.sha256',FOCUS/'contours.sha256',
        *[FOCUS/(k+'.sha256') for k in NETWORKS]])
if __name__=='__main__':main()

