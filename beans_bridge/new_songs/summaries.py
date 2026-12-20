"""Bird-level paired uncertainty, stratified by species. Results are not tuned here."""
from collections import defaultdict

import numpy as np
from common import ROOT,check,save,jread,freeze
from decisions import F,METHODS,dataset

COHORTS=('zf','bf','canary')
TESTS=(('primary','printed'),('primary','control'),('alternative','baseline'),
       ('primary','direction'),('primary','length'),('primary','constant'),('primary','chronological'),
       ('primary','honest'),('primary','repeat'),('primary','ward'),('primary','single'),
       ('null','null_ward'),('frequent','frequent_ward'),('full','bare'),('full','other'),('full','permuted'))
SEED=19351


def compare(values,metadata):
    eligible={c:v for c,v in values.items() if v is not None}
    if not eligible:
        return dict(n=0)
    birds=defaultdict(list)
    for c,v in eligible.items():
        m=metadata[c]
        birds[m['dataset'],m['bird']].append(v)
    by_id={k:float(np.mean(v)) for k,v in sorted(birds.items())}
    parts=sorted({k[0] for k in birds})
    estimates=[]
    weighted=[]
    rng=np.random.default_rng(SEED)
    for species in parts:
        v=np.array([d for (s,b),d in by_id.items() if s==species])
        estimates.append(rng.choice(v,size=(19999,len(v)),replace=True).mean(1))
        weighted.extend(v/(len(parts)*len(v)))
    ci=np.quantile(np.mean(estimates,axis=0),[.025,.975]).tolist()
    weights=np.asarray(weighted)
    count=0
    for size in [10000]*9+[9999]:
        signs=rng.integers(0,2,(size,len(weights)),dtype=np.int8)*2-1
        count+=int(np.sum(np.abs(signs@weights)>=abs(weights.sum())-1e-10))
    x=np.array(list(eligible.values()))
    drops=[float(np.mean([v for c,v in eligible.items()
                   if (metadata[c]['dataset'],metadata[c]['bird'])!=key])) for key in by_id] if len(by_id)>1 else []
    return dict(n=len(x),birds=len(birds),clip_mean=float(x.mean()),bird_mean=float(weights.sum()),
             ci95=ci,p_flip=(count+1)/100000,wins=int(sum(x>1e-10)),losses=int(sum(x< -1e-10)),
             ties=int(sum(abs(x)<=1e-10)),leave_bird_out=[min(drops),max(drops)] if drops else [],
             by_species={s:float(np.mean([v for c,v in eligible.items() if metadata[c]['dataset']==s])) for s in parts})


def pair(a,b):
    return {c:v-b[c] for c,v in a.items() if v is not None and b[c] is not None}


def aggregate(x):
    fields=['joint_f1','event_f1','ari','covered_joint','f1_20','voiced_iou','silent_iou',
            'strict_joint','extended_joint','repeat_f1','types','human_types']
    totals=['n_units','n_ref','proposals','typed','timed','errors','cut','complete','strict',
            'endpoints','grid','motif_claimed','motif_in_reply','motif_supported','exhausted']
    a={k:sum(int(r[k]) for r in x) for k in totals}
    means={}
    for k in fields:
        v=[z[k] for z in x if z[k] is not None]
        means[k]=float(np.mean(v)) if v else None
    return dict(n=len(x),means=means,totals=a)


def annotate(rows,metadata):
    entries={}
    tests={}
    for name in ('all',*COHORTS):
        members=[r for r in rows if name=='all' or r['species']==name]
        entries[name]={m:aggregate([r for r in members if r['method']==m]) for m in METHODS}
    for measure in ('joint_f1','ari','strict_joint'):
        methods={m:{r['clip']:r[measure] for r in rows if r['method']==m} for m in METHODS}
        tests[measure]={a+'-'+b:compare(pair(methods[a],methods[b]),metadata) for a,b in TESTS}
        if measure=='joint_f1':
            joint={c:(methods['primary'][c]-methods['control'][c]+methods['alternative'][c]-methods['baseline'][c])*.5
                   for c in metadata}
            tests[measure]['two_frames']=compare(joint,metadata)
    null=np.load(F/'order-null.npy')
    value=entries['all']['primary']['means']['joint_f1']
    shuffle=dict(trials=len(null),mean=float(np.mean(null)),max=float(np.max(null)),interval=np.quantile(null,[.025,.975]).tolist(),
                 at_least=int(np.sum(null>=value-1.e-10)),p=(1+int(np.sum(null>=value-1.e-10)))/(len(null)+1))
    return dict(groups=entries,paired=tests,permutation=shuffle)


def attention(rows,metadata):
    result={}
    cases={}
    for k in ('auc','follower','boundary','boundary4','context_auc','angle_auc'):
        entries=defaultdict(dict)
        for r in rows:
            entries[r['arm']+'/'+r['channel']][r['clip']]=r[k]
        result[k]={}
        for label,d in entries.items():
            eligible=[v for v in d.values() if v is not None]
            if eligible:
                result[k][label]=dict(n=len(eligible),clip=float(np.mean(eligible)),
                                        by_species={s:float(np.mean([v for c,v in d.items() if v is not None and
                                        metadata[c]['dataset']==s])) for s in COHORTS
                                        if any(v is not None and metadata[c]['dataset']==s for c,v in d.items())})
        base=entries['full/selected']
        cases[k]={a:compare(pair(base,entries[a]),metadata) for a in
                ('random/selected','permuted/selected','full/matched','full/cosine','full/past50','full/past200')}
    return dict(means=result,selected_over=cases)


def main():
    check(F/'grades.sha256')
    check(F/'angles.sha256')
    clips=dataset()
    groups=annotate(jread(F/'grades.json'),clips)
    visual=attention(jread(F/'angles.json'),clips)
    refs=jread(F/'reference.json')['clips']
    status={k:sum(t[k] for t in refs.values()) for k in ('overlaps','earlier','outside','nonpositive')}
    status.update(empty=[c for c,v in refs.items() if not v['ref']],units=sum(len(v['ref']) for v in refs.values()))
    summary=dict(reference=status,annotations=groups,attention=visual)
    save(F/'summary.json',summary)
    freeze(F/'summary.sha256',[F/'summary.json',F/'grades.sha256',F/'angles.sha256'])
    print('Reference',status)
    for m in METHODS:
        a=groups['groups']['all'][m]
        print(m,a['totals']['typed'],a['totals']['proposals'],
              {k:round(a['means'][k],4) if a['means'][k] is not None else None
                  for k in ('joint_f1','event_f1','ari','strict_joint')})
    for m in ('primary-printed','primary-control','two_frames','full-other'):
        print(m,groups['paired']['joint_f1'][m])
    print('Permutation',groups['permutation'])
    for k in ('auc','context_auc','angle_auc'):
        print(k,{n:round(m['clip'],4) for n,m in visual['means'][k].items() if n.startswith('full/')})


if __name__=='__main__':
    main()
