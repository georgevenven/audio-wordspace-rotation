"""Open candidates always come from this waveform alone. Targeted scores stay private to their question."""
from common import *
from collections import defaultdict
from functools import lru_cache
from difflib import get_close_matches
from concurrent.futures import ThreadPoolExecutor
import sys,re,csv,time,numpy as np
from more import SCENE_EXTRAS
from perch import SCENES
sys.path.insert(0,str(OFFICIAL))
from beans_next.post_process.answers import question_options
REF='t3-vocalization-referring-mcq'
OVER='t3-vocalization-cooccurrence-binary'
SCENE_TASKS=SCENES+SCENE_EXTRAS
assert len(SCENE_TASKS)==len(set(SCENE_TASKS))==21
assert hashfile(BASE/'beans_gap/perch/groups.csv')=='f7e5909095c338a4975457f2052bd7080328d7ee379aeedbf328059a4c6bf6ea'
perch=list(csv.DictReader((BASE/'beans_gap/perch/groups.csv').open()))
birds={x['name']:i for i,x in enumerate(perch) if x['group']=='Aves'}
bn={s.split('_')[0]:i for i,s in enumerate((ROOT/'sources/bn_labels.txt').read_text().splitlines())}
NAMES=list(birds)
PI=np.array(list(birds.values()))
BI=np.array([bn.get(s,-1) for s in NAMES])
INDEX={n:i for i,n in enumerate(NAMES)}
ALIASES={'Sylvia undata':'Curruca undata','Regulus calendula':'Corthylio calendula','Sylvia communis':'Curruca communis'}
@lru_cache(None)
def resolve(name):
    s=name.strip(' *_.')
    s=ALIASES.get(s,s)
    if s in INDEX:return s
    potential=get_close_matches(s,NAMES,n=1,cutoff=.9)
    return potential[0] if potential else None

def text_of(r):
    return r['question'].split('</Audio>')[-1].split('Question:')[-1].strip().replace('*','')
def names_in(r):
    t=r['task']
    if t in T3[::2]:return [v.strip(' *') for v in question_options(r).values()]
    if t not in [REF,OVER]:return []
    result=re.findall(r'(?<= )([A-Z][\w-]+ [a-z-]+)',text_of(r).split('Options:')[0])
    if t==OVER:assert len(result)==2,result
    else:assert len(result) in (0,1)
    return result
def stem(r):return Path(r['paths'][0]).stem
def rows(t):return jread(D/(t+'.json'))
def activations(which,f):
    with np.load(ROOT/'cache'/which/(f+'.npz')) as z:
        return z['l'].astype('f').max(0)

def entry(job):
    f,requested=job
    p=activations('t3',f)[PI]
    b=activations('bn_main',f)[BI]
    l=activations('bn_local',f)[BI]
    # Combine recognizers in units relative to a plausible detection in each.
    # Scores are uncalibrated. Higher values indicate stronger support.
    solo=p-8.8
    song=.58*solo+.28*np.clip(b+2,-7,7)+.14*np.clip(l+1.7,-7,7)
    score=np.where(BI>=0,song,solo-.45)
    top=np.argsort(score)[-7:][::-1]
    names=[NAMES[i] for i in top]
    # Never let requested names change the set or scores of open candidates.
    wanted=set(names).union(requested)
    val={}
    for name in sorted(wanted):
        i=INDEX[name]
        val[name]=[round(float(q),4) for q in (score[i],p[i],b[i] if BI[i]>=0 else -20,l[i] if BI[i]>=0 else -20)]
    return f,dict(open=names,scores=val)
def main():
    partial=sys.argv[1:]==["primary"]
    start=time.time()
    requested=defaultdict(set)
    n=0;unknown=Counter();usages=0
    for task in (SCENES if partial else SCENE_TASKS):
        for r in rows(task):
            f=stem(r);names=requested[f];n+=1
            for name in names_in(r):
                s=resolve(name)
                if s:names.add(s)
                else:unknown[name]+=1
                usages+=1
    print('rows',n,'recordings',len(requested),'unmapped',sum(unknown.values()),'of',usages,unknown.most_common(5))
    catalog={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,(f,x) in enumerate(pool.map(entry,sorted(requested.items())),1):
            catalog[f]=x
            if i%1000==0:print(i,round(time.time()-start,2),flush=True)
    if not partial and (S/'primary.json').exists():
        for f,old in jread(S/'primary.json').items():assert catalog[f]==old
    save(S/('primary.json' if partial else 'catalog.json'),catalog,True)
    print('mean candidate count',np.mean([len(c['scores']) for c in catalog.values()]),'seconds',time.time()-start)
if __name__=='__main__':main()
