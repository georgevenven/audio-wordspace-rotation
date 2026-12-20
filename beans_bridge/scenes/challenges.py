"""Same readout for all five attributes. Open questions only see independently proposed names."""
from catalog import *
from choices import task,freeze_jobs
from scipy.special import expit
from math import log
AT=S/'attributes'
ATTR=dict(zip(T3,[k for k in ATTRS for _ in range(2)]))
ORD='first second third fourth fifth sixth seventh eighth ninth tenth'.split()
BIO="You are a bioacoustician. Choose one species and reply with its letter only."
GUIDE=(" The audio was measured by two fixed wildlife recognizers. The numbers are noisy. "
       "Evidence from 0 to 100 is strength of detection. Low numbers often mean absent or background. "
       "False matches may copy stronger calls. Favor likely real singers. "
       "The intervals are estimated calls in seconds. The individual notes of one song can be split, or two close events merged.")
HINTS={
 ATTRS[0]:" Infer the requested call in chronological order by onset. Include distinct repeated calls by the same animal. Calls can overlap. Weak detectors sometimes miss a call.",
 ATTRS[1]:" Estimate which singer reaches the highest pitch. Use the estimated active frequency bands, strong peaks and your knowledge of these animals' sounds. Very high weak bands can be harmonics.",
 ATTRS[2]:" Estimate which singer reaches the lowest pitch. Use estimated active bands, strong peaks and your knowledge of these animals' calls. Low rumble and high harmonics may be unrelated.",
 ATTRS[3]:" Identify the longest individual song or call. Several notes may form a continuous phrase. Do not prefer a series of unrelated short calls solely for its count.",
 ATTRS[4]:" Find who produces the most distinct vocalizations. Repetitions and sustained presence both help. Loudness alone is unreliable."}
def observation(f):
    return jread(ROOT/'cache/eventmap'/(f+'.json'))
def candidates(r,scene):
    if r['task'].endswith('mcq'):return names_in(r)
    return sorted(scene['open'],key=lambda n:rank('spelling',n))
def options(r,names):
    title=text_of(r).split('Options:')[0].strip()
    opts='\n'.join(f"{c}) {s}" for c,s in zip('ABCDEFG',names))
    return f'{title}\n{opts}'
def detect(s):return int(round(100*expit(s/1.25)))
def note(attr,x):
    if x is None:return 'no recognizer entry'
    info=f"evidence {detect(x['score'][0])}"
    if attr in ATTRS[1:3]:
        lo,a,m,b,hi,mode=x['freq']
        return f'{info}, strong band {a}–{b} Hz, peak {mode} Hz, median {m} Hz, extent {lo}–{hi} Hz'
    intervals=', '.join(f'{a:g}–{b:g}' for a,b,_,_ in x['events'][:8])
    if attr==ATTRS[3]:return f"{info}, longest {x['longest']:g} s, intervals {intervals}"
    if attr==ATTRS[4]:return f"{info}, {len(x['events'])} call groups, {x['pulses']} peaks, active {x['active']:g} s, intervals {intervals}"
    return f"{info}, intervals {intervals}, strongest at {x['time_peak']:g}"
def order(r):
    q=text_of(r).split('Options:')[0].lower()
    return next(i for i,w in enumerate(ORD) if w in q)
def pick(r,hits):
    attr=ATTR[r['task']]
    w=np.array([expit(x['score'][0]/1.25) if x else 0 for x in hits])
    strongest=int(w.argmax())
    possible=[j for j,x in enumerate(hits) if x and w[j]>=max(.1,.26*w.max())]
    if not possible:return strongest
    if attr==ATTRS[0]:
        events=sorted([(t0,j) for j in possible for t0,t1,h,m in hits[j]['events']])
        return events[min(len(events)-1,order(r))][1]
    def rating(j):
        x=hits[j]
        if attr==ATTRS[3]:return x['longest']*w[j]**.45
        if attr==ATTRS[4]:return (len(x['events'])+.16*x['pulses']+.2*x['active'])*w[j]**.5
        lo,a,m,b,hi,peak=x['freq']
        if attr==ATTRS[1]:return (.42*log(m)+.36*log(b)+.22*log(peak))+.19*log(w[j])
        assert attr==ATTRS[2]
        return -(.42*log(m)+.36*log(a)+.22*log(peak))+.19*log(w[j])
    return max(possible,key=rating)
def pair(r,scene):
    attr=ATTR[r['task']]
    names=candidates(r,scene)
    letters='ABCDEFG'[:len(names)]
    assert 2<=len(names)<=7
    if r['task'].endswith('mcq'):
        assert list(question_options(r))==list(letters.lower())
    records=[scene['measure'].get(resolve(n)) for n in names]
    lines=[f"Recording length {scene['seconds']:.2f} s"]
    for c,n,x in zip(letters,names,records):
        lines.append(f'{c} {n} | {note(attr,x)}')
    title=options(r,names)
    q=task('\n'.join(lines)+'\n\n'+title,letters,BIO+GUIDE+HINTS[attr])
    def strongest(field):
        score=[x['score'][field] if x else -30 for x in records]
        return letters[int(np.argmax(score))]
    fixed=dict(rank=strongest(0),perch=strongest(1),birdnet=strongest(2),rule=letters[pick(r,records)])
    return q,dict(names=names,**fixed)
def prep(control=False):
    AT.mkdir(exist_ok=True)
    src=['docs/scenes.md','scenes/catalog.py','scenes/challenges.py',*['data/'+t+'.json' for t in T3]]
    jobs={};blind={}
    for t in T3:
        if control and not t.endswith('mcq'):continue
        for r in rows(t):
            assert r['id'] not in jobs
            if control:
                n=names_in(r)
                jobs[r['id']]=task(options(r,n),'ABCDEFG'[:len(n)],BIO+' No observation is available. Give your best estimate from the wording and your knowledge of how each species sounds.')
            else:
                q,h=pair(r,observation(stem(r)))
                jobs[r['id']]=q
                blind[r['id']]=h
    if control:freeze_jobs(AT/'prior',jobs,src)
    else:
        save(AT/'blind.json',blind,True)
        extras=['scenes/'+n+'.py' for n in ['attribute','derivative','replay','birdnet','occlude','localize']]
        extras+=['scenes/catalog.json','scenes/attributes/blind.json','bridge/perch.py','sources/bn_labels.txt']
        freeze_jobs(AT/'measured',jobs,src+extras)
if __name__=='__main__':prep('control' in sys.argv)
