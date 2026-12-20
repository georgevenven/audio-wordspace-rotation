"""Prediction-only side of temporal reasoning. No benchmark targets."""
from challenges import *
from flight import FLIGHT_TASKS,TOTAL
from scipy.special import expit
TMP=S/'temporal'
NUMBER='no one two three four five six seven eight nine ten'.split()
FTHRESH=2.25
def number_option(r,n):
    def dist(label):
        numbers=[NUMBER.index(k) for k in label.split() if k in NUMBER]
        lo=min(numbers)
        hi=1000 if 'more' in label else max(numbers)
        return max(n-hi,lo-n,0)
    opt=question_options(r)
    return min(opt,key=lambda k:dist(opt[k])).upper()
def time_option(r,sec,when):
    def meaning(q):
        if 'not ' in q or 'no ' in q:return 3
        if 'start' in q or 'beginning' in q:return 0
        if 'middle' in q:return 1
        assert 'end' in q,q
        return 2
    d={meaning(q):k.upper() for k,q in question_options(r).items()}
    assert len(d)==4
    return d[3 if when is None else min(2,int(when*3/sec))]
def answer_format(r):
    if r['task']==TOTAL:return [str(i) for i in range(61)],'Reply with one integer.'
    if r['task'] in (OVER,FLIGHT_TASKS[1]):return ['Yes','No'],'Reply Yes or No.'
    return 'ABCD','Reply with just the letter.'
def night(r,scene):
    evt=scene['events']
    duration=scene['seconds']
    def decide(threshold):
        count=sum(e['score']>=threshold for e in evt)
        if r['task']==REF:return time_option(r,duration,evt[0]['at'] if count else None)
        if r['task']==TOTAL:return str(count)
        if r['task']==FLIGHT_TASKS[0]:return number_option(r,count)
        return 'Yes' if count else 'No'
    fixed=dict(rule=decide(FTHRESH),loose=decide(1.),strict=decide(3.5))
    observation=[f"Night recording, {duration:.2f} seconds. Possible flight notes by strength."]
    for e in evt[:9]:
        observation.append(f"{e['at']:g} s | score {e['score']}, {e['len_ms']} ms, {e['hz']} Hz, span {e['span']} Hz")
    if not evt:observation.append('No tone detected.')
    if len(evt)>9:observation.append(f"{len(evt)-9} more weaker candidates.")
    instruction=("Detect brief bird flight calls among noisy spectral ridges. "
        "A score of 4 or more is strong evidence, around 2 to 3 is plausible, below 1 often means noise. "
        "Prefer short, slightly changing notes over stationary insects or broad clicks. "
        "An empty recording is possible. For time localization, compare the strongest likely note to the recording length. ")
    letters,end=answer_format(r)
    return task('\n'.join(observation)+'\n'+text_of(r),letters,instruction+end),fixed
def named(r,scene):
    names=names_in(r)
    secs=scene['seconds']
    calls=[scene['measure'].get(resolve(n)) for n in names]
    lines=[f"Length {secs:.2f} seconds."]
    for n,x in zip(names,calls):
        info=note(ATTRS[0],x)
        if x:info+=f", time centroid {x['mid']:g} s"
        lines.append(f"{n} | {info}")
    if r['task']==REF:
        assert len(calls)==1
        x=calls[0]
        def decide(threshold,field):
            hit=x and x['score'][0]>threshold
            return time_option(r,secs,x[field] if hit else None)
        fixed=dict(rule=decide(-1.75,'time_peak'),loose=decide(-3,'mid'),strict=decide(-.35,'time_peak'))
        instruction=("Locate a named animal in thirds of the recording. Evidence is strength on a 0 to 100 scale, "
          "not a probability. Low levels may indicate weak calls or absence. "
          "Use the main peak and position of the detected intervals. ")
    else:
        assert r['task']==OVER
        def decide(margin):
            a,b=calls
            if not a or not b:return 'No'
            overlap=max(min(d,y)-max(c,x) for c,d,_,_ in a['events'] for x,y,_,_ in b['events'])
            return 'Yes' if overlap>margin else 'No'
        fixed=dict(rule=decide(.02),loose=decide(-.18),strict=decide(.18))
        instruction=("Judge whether calls of two wild animals ever overlap. Approximate intervals in seconds are listed. "
          "Partial overlap counts even when peaks differ. Very similar times can be recognizer confusion. "
          "Allow for small time errors. Evidence represents detection strength from 0 to 100. ")
    letters,end=answer_format(r)
    return task('\n'.join(lines)+'\n'+text_of(r),letters,instruction+end),fixed
def build():
    TMP.mkdir(exist_ok=True)
    flights=jread(S/'flight.json')
    jobs={};blind={}
    for t in [OVER,REF]+FLIGHT_TASKS:
        for r in rows(t):
            is_flight='flight' in text_of(r).lower()
            if is_flight:q,fixed=night(r,flights[stem(r)])
            else:q,fixed=named(r,observation(stem(r)))
            jobs[r['id']]=q
            blind[r['id']]=dict(origin='flight' if is_flight else 'named',**fixed)
    save(TMP/'blind.json',blind,True)
    deps=['docs/temporal.md','docs/scenes.md','scenes/temporal.py','scenes/challenges.py','scenes/flight.py','scenes/catalog.py','scenes/flight.json','scenes/temporal/blind.json','scenes/localize.py']
    deps+=['data/'+t+'.json' for t in [OVER,REF]+FLIGHT_TASKS]
    freeze_jobs(TMP/'glimmer',jobs,deps)
if __name__=='__main__':
    if 'test' in sys.argv:
        flights=jread(S/'flight.json')
        for t in FLIGHT_TASKS+[REF]:
            for r in rows(t):
                if 'flight' in text_of(r).lower():night(r,flights[stem(r)])
                if t==REF:time_option(r,10,None)
        print('All options accounted for.')
    else:build()
