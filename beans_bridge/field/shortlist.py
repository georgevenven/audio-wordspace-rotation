"""Role of the language model when frozen names are available. Each test window stands alone."""
from named import *
from choices import task,freeze_jobs
F=FIELD/'dcase-jobs'
SYS="""Identify the most plausible target sound in a two-second wildlife recording. Presence is optional. A rare event might be a very short flight call. High global rank and a rise in the species detector over a synthetic stationary background are useful. Very weak species responses or steady background alone are reasons to prefer None. Multiple call types can share one species detector. Infer the most plausible call type from temporal and frequency information. Choose Other Animal only if a distinct unlisted animal is audible. Reply with just the letter for the best single option."""


def model(view,names):
    raw=np.array(view['value'])
    ranks=np.array(view['rank'])
    change=raw-raw[2]
    r=np.log(12/ranks)+.78*np.clip(change,-2,5)
    r[1]-=1.3
    r=np.where(ranks<=220,r,-25.)
    output={};noise={};detail={}
    for i,name in enumerate(names):
        time=int(r[:2,i].argmax())
        output[name]=float(r[time,i])
        noise[name]=float(r[2,i])
        detail[name]=(int(ranks[time,i]),round(float(change[time,i]),1),time)
    return output,noise,detail


def combine(a,b):
    def fuse(x,y):return max(x,y)+.25*min(2,max(-2,min(x,y)))
    return {s:fuse(v,b[s]) if s in b else v for s,v in a.items()}


def accepted(merit):
    threshold=max(0,max(merit.values())-1.5)
    return [s for s,v in merit.items() if v>0 and v>=threshold]


def indices(species):
    return [i for i,s in enumerate(SPECIES) if s in species]


def render_reading(name,r):
    k,d,s=r[name]
    speed='slow' if s else 'raw'
    return f'{k} {d:+.1f} {speed}'


def choose(q,merit,pa,ba,notes):
    selected=sorted([s for s,v in merit.items() if v>-1.30],key=lambda s:-merit[s])[:3]
    if not selected and not notes['total']:return None,None,[]
    text=[q['prompt'],'Consider only the options below. Rank 1 is strongest among all species. Next is logit gain over stationary background and analysis rate.']
    for name in selected:
        group='/'.join(LABELS['dcase'][j] for j in indices([name]))
        signal=group+' | Perch '+render_reading(name,pa)
        if name in ba:signal+=' | BirdNET '+render_reading(name,ba)
        text.append(signal)
    text.append(f"Detected {notes['total']} candidate events. Strongest events give ms onset, ms duration, peak frequency through thirds in Hz, fraction in strongest bin.")
    for t,l,f,c in sorted(notes['notes']):
        text.append(f"{t} {l} "+'/'.join(str(y) for y in f)+f' {c:.2f}')
    allowed=indices(selected)+[SPECIES.index(None),-1]
    order=sorted(allowed,key=lambda k:rank('dcase-options',k))
    assert 2<=len(order)<=8
    codes=dict(zip('ABCDEFGH',order))
    for key,j in codes.items():text.append(key+') '+('None' if j<0 else LABELS['dcase'][j]))
    return task('\n'.join(text),list(codes),SYS),codes,indices(selected[:1])


def process(q,e):
    a,az,pa=model(e['perch'],UNIQUE)
    b,bz,ba=model(e['birdnet'],BIRDS)
    fusion=combine(a,b)
    direct={k:indices(accepted(v)) for k,v in [('species',fusion),('perch',a),('birdnet',b),('stationary',combine(az,bz))]}
    direct['first_global']=indices([s for m,names in [('perch',UNIQUE),('birdnet',BIRDS)]
                                       for s,i in zip(names,e[m]['rank'][0],strict=True) if i==1])
    job,codes,direct['first_candidate']=choose(q,fusion,pa,ba,e['events'])
    return job,dict(mapping=codes,decisions=direct)


def inspect_probe():
    data=jread(ROOT/'cache/dcase-probe.json')
    outputs=[process(dict(prompt='Which sound?'),r) for r in data.values()]
    print('job count',sum(bool(job) for job,r in outputs),'of',len(outputs))
    print('options',Counter(len(r['mapping'] or {}) for job,r in outputs))
    print('predicted positives, unscored',Counter(k for job,r in outputs for k,v in r['decisions'].items() if v))


def main():

    check(FIELD/'named.sha256')
    items=fileset('dcase');values=jread(FIELD/'named.json')
    assert values.keys()==items.keys()
    direct={};jobs={}
    for k,q in items.items():
        job,r=process(q,values[k])
        if job:jobs[k]=job
        direct[k]=r
    save(FIELD/'dcase-direct.json',direct,True)
    freeze_jobs(F,jobs,['field/base.py','field/named.sha256','field/shortlist.py','field/dcase-direct.json','docs/field.md','docs/dcase.md'])
    print(len(jobs),'language decisions of',len(direct),'clips')


if __name__=='__main__':
    if 'test' in sys.argv:inspect_probe()
    else:main()
