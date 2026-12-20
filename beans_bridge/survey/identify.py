"""Sound recognition, name lookup, and the masked-neighbor task. No key access."""
from interpreter import *
from table import *
import time
from functools import lru_cache

SCIENTIFIC=[f'unseen-{level}-{form}' for level in LEVELS for form in ['cmn','sci','tax']]
NAMES=[*SCIENTIFIC,'cbi','enabirds','rfcx','watkins']
PROXY=A/'neighbors'
P_IDX=np.array([PI.get(n,-1) for n in SPECIES])
B_IDX=np.array([BI.get(n,-1) for n in SPECIES])
SID={n:i for i,n in enumerate(SPECIES)}
AVIAN=np.array([parentage(n)[-1]=='Aves' or GROUP.get(n)=='Aves' for n in SPECIES])
WILD=np.array([PI.get(n,-1)>=0 or BI.get(n,-1)>=0 for n in SPECIES])
assert WILD.all()
MISSING=-1000.


def scores(features):
    pm=features['p_max'][:,P_IDX]
    pr=features['p_extra'][:,P_IDX]
    pa=features['p_mean'][:,P_IDX]
    b=features['b_max'][:,B_IDX]
    l=features['b_local'][:,B_IDX]
    ba=features['b_mean'][:,B_IDX]
    # Frozen units as in scenes/catalog.py. On short clips take the mean of the maximum and the padded view.
    p=.5*(pm+np.maximum(pm,pr))-8.8
    q=np.clip(b+2,-7,7)
    r=np.clip(l+1.7,-7,7)
    def fuse(p,q,r):
        main=.58*p+.28*q+.14*r
        return np.where(B_IDX<0,p-.45,np.where(P_IDX<0,.72*q+.28*r-.45,main))
    peak=fuse(p,q,r)
    avg=fuse(pa-8.8,np.clip(ba+2,-7,7),r)
    output=dict(peak=peak,main=.72*peak+.28*avg,perch=np.where(P_IDX<0,MISSING,pm-8.8),
           birdnet=np.where(B_IDX<0,MISSING,b+2))
    assert all(np.isfinite(x).all() for x in output.values())
    return output


def restricted(values,subset):
    return np.stack([values[:,[SID[n] for n in group]].max(1) if group else np.full(len(values),MISSING)
                     for group in subset],axis=1)


def detection(task,s,links):
    labels=vocabulary(task)
    ix=[i for i,k in enumerate(labels) if k!='None']
    target=[x for x in labels if x!='None']
    allowed=[links[n] for n in target]
    ids={name for group in allowed for name in group}
    vals={k:restricted(s[k],allowed) for k in ['peak','perch','birdnet']}
    if task=='enabirds':
        j=target.index('Other Bird')
        mask=AVIAN.copy()
        mask[[SID[n] for n in ids]]=False
        for k,z in vals.items():
            # Unlisted species are many. Require an extra unit of confidence.
            z[:,j]=s[k][:,mask].max(1)-1
    peak=vals['peak']
    modes={k:v>=0 for k,v in vals.items()}
    modes['strict']=peak>=1
    modes['sensitive']=peak>=-1
    modes['any']=np.ones_like(peak,bool)
    modes['none']=np.zeros_like(peak,bool)
    modes['top']=peak==peak.max(1,keepdims=True)
    modes['global']=peak>=s['peak'].max(1,keepdims=True)-1.e-5
    modes['matched']=((peak>=-1)&(peak>=peak.max(1,keepdims=True)-2.5))|(peak>=.5)
    assert len(ix)==len(target)
    for i in range(len(peak)):
        yield {k:', '.join(label for label,flag in zip(target,v[i],strict=True) if flag) or 'None'
               for k,v in modes.items()}


def top(scores,labels):
    return [labels[i] for i in scores.argmax(axis=1)]


def open_scores(s,f):
    return dict(open_perch=top(f['p_max'],P),open_perch_avg=top(f['p_mean'],P),
           open_fused=top(s['main'],SPECIES),open_peak=top(s['peak'],SPECIES))


def simple(task,s,f,links):
    targets=list(links)
    decisions={k:top(restricted(x,links.values()),targets) for k,x in s.items() if k!='birdnet' or task!='watkins'}
    raw=open_scores(s,f)
    if task=='cbi':
        raw['open_birds']=top(s['main'][:,AVIAN],np.asarray(SPECIES)[AVIAN].tolist())
    for i in range(len(s['main'])):
        yield {**{k:v[i] for k,v in decisions.items()},
               **{k:registry_name(v[i],'cmn') for k,v in raw.items()}}


@lru_cache(None)
def hierarchy(level,n):
    return relation(level,n)


def masked(level,values):
    surviving=candidates(level,True)
    subset=values[:,[SID[n] for n in surviving]]
    best=np.argpartition(-subset,5,axis=1)[:,:5]
    for row,ids in zip(subset,best,strict=True):
        order=sorted(ids,key=lambda i:(-float(row[i]),surviving[i]))
        names=[surviving[i] for i in order]
        assert not blocked(level).intersection(names)
        # The absolute distance is unknown. Compare relative evidence of the five closest reference taxa.
        score=np.asarray(row[order],float)
        w=soft(score/1.2)
        preference=w@np.stack([np.power(3.,hierarchy(level,n)) for n in names])
        refs=sci_names(level)
        selected=max(range(len(refs)),key=lambda j:(preference[j],rank('ambiguity',refs[j])))
        yield dict(proxies=names[:3],source=refs[selected],top_neighbor=names[0])


def holdout(level,s,f):
    names=sci_names(level)
    direct={k:top(restricted(x,[[n] if n in SID else [] for n in names]),names) for k,x in s.items()}
    open_set=open_scores(s,f)
    for i,other in enumerate(masked(level,s['main'])):
        yield dict(open={k:v[i] for k,v in open_set.items()},closed={k:v[i] for k,v in direct.items()},**other)


def identify(partial=False):
    start=time.monotonic()
    base={}
    for t in ['cbi','enabirds','rfcx','watkins',*LEVELS]:
        rows=releases([t] if t not in LEVELS else [k for k in SCIENTIFIC if k.startswith('unseen-'+t+'-')],partial=partial)
        lookup=match(t) if t not in LEVELS else None
        store={}
        for keys,feat in batches(rows):
            active=scores(feat)
            if t in ('enabirds','rfcx'):
                decisions=detection(t,active,lookup)
            elif t in ('watkins','cbi'):
                decisions=simple(t,active,feat,lookup)
            else:
                decisions=holdout(t,active,feat)
            store.update(dict(zip(keys,decisions,strict=True)))
        base[t]=store
        assert len(store)==len(set(signal_id(r) for r in rows))
        print(t,len(rows),len(store),'distinct signals',round(time.monotonic()-start,1),'s')
    return base


def neighbors(base):
    jobs={};book={}
    for level in LEVELS:
        attr=sorted(set(tuple(r['proxies']) for r in base[level].values()))
        book[level]=attr
        classes=sci_names(level)
        desc=('The recording is from one of the species below. A wildlife sound recognizer has no output '
              'for any of these species. Based on similarities in vocalizations, relatives, habitat and '
              'likely confusion, choose the species that would best explain its imperfect matches.')
        source=[', '.join(group) for group in attr]+['no matches are available. Use only a general prior.']
        assert all(not blocked(level).intersection(group) for group in attr)
        for run in PASS:
            jobs.update(choices_for('proxy-'+level,run,classes,desc,source,'Top three matches, strongest first:'))
    return jobs,book


def main(partial=False):
    output=identify(partial)
    jobs,book=neighbors(output)
    print('masked questions',len(jobs))
    if not partial:
        save(A/'named.json',output,True)
        save(A/'proxy.json',book,True)
        freeze_jobs(PROXY,jobs,[*SEMANTIC,'survey/identify.py','survey/named.json','survey/proxy.json',
                  'survey/features.sha256','survey/release.sha256'])


if __name__=='__main__':
    main('test' in sys.argv)
