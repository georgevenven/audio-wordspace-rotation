"""Per-clip event records. No class or identity information from any other recording."""
from echo import *
from choices import task,freeze_jobs,render
from collections import defaultdict

MODES=['neural','no_matrix','hidden','similarity','fewer_cues','spectrum','wrong']
ARMS={FINCH:MODES+['wrong_matrix','crop'],'lifestage':MODES+['rotate'],'call-type':MODES}
LIFE='lifestage';CALL='call-type'
LAB={t:q['labels'] for t,q in SETTINGS.items()}
INSTRUCTIONS={
    FINCH:('Listen through the acoustic evidence. A sequence may include calls from one zebra finch or several. '
    'Compare voice quality across notes. Similar shape, pitch and timbre, including recurring motifs, support one bird. '
    'Distinct timbre families, abruptly different registers or repeated exchanges can support several birds. '
    'One individual can make different syllables. Neither many notes nor silence alone proves the number of birds. '
    'Give your most likely answer as one word, One or More.'),
    LIFE:('Infer the life stage of the audible bird from the acoustic evidence. Adult birds can give both calls and structured songs. '
    'An immature bird may make repetitive begging calls, or a short, uneven version of an adult vocalization. '
    'Nestlings are especially young. Give one letter only.'),
    CALL:('Infer the vocalization type of the focal bird. Songs often form organized phrases of different notes or trills. '
    'Calls are often short and isolated or the same simple sound repeated. A very rapid series may be one trill. '
    'A long recording need not contain a song. Give one word only, call or song.')}
def scale(v):return int(round(100*v))

def table(x,mode):
    n=len(x['notes'])
    rows=[]
    if mode!='similarity':
        rows.append(f"Clip {x['span']} ms. {x['events']} candidate events. Active during {x['active']}% of the clip. Showing {n} prominent events.")
        if mode!='hidden':rows.append(f"Level range {round(x['spread'])} dB.")
        fields='Event | start ms | length ms'
        if mode!='hidden':fields+=' | dB from loudest'
        spectral=mode not in ('hidden','fewer_cues')
        if spectral:fields+=' | peak Hz in thirds | center Hz | concentration %'
        rows.append(fields)
        for j,d in enumerate(x['notes'],1):
            line=f"{j} | {d['t']} | {d['length']}"
            if mode!='hidden':line+=f" | {d['relative']}"
            if spectral:
                line+=' | '+' '.join(map(str,d['hz']))+f" | {d['center']} | {d['clarity']}"
            rows.append(line)
        if spectral:rows.append('Peaks may be harmonics. Concentration is higher for a few clear spectral peaks.')
    return rows
def triangle(x):
    h=scale(x['half'])
    m=np.asarray(x['similarity'])
    n=len(m)
    out=[f'Timbre resemblance of {n} events, from -100 to 100. Higher means more alike. '
         f'Two halves of one event typically score {h}. Each row lists comparisons with earlier events in order.']
    for i in range(1,n):
        out.append(str(i+1)+' | '+' '.join(str(scale(q)) for q in m[i,:i]))
    return out

def options(name,rot):
    if name==LIFE:
        return ' '+' '.join(c+') '+v for c,v in zip('ABC',np.roll(LAB[name],rot),strict=True)),'ABC'
    return '',LAB[name]
def message(r,x=None,mode=None,mismatch=None):
    name=r['task']
    opt,symbols=options(name,int(mode=='rotate'))
    opening=INSTRUCTIONS[name]
    if x is None:
        lines=['There is no audio evidence. Give the most plausible answer.']
    else:
        lines=table(x,mode)
        if mode not in ('no_matrix','fewer_cues'):
            z=mismatch if mode=='wrong_matrix' else x
            assert len(z['notes'])==len(x['notes'])
            lines+=triangle(z)
    return task('\n'.join(lines+[r['prompt']+opt]),symbols,opening)

def rules(name,r,signals):
    x=signals['neural'];n=x['events']
    def labels(z):return 'More' if z else 'One'
    def multiple(obs):
        return obs['half']-obs['quartiles'][0]>.16 or obs['half']-obs['weak']>.18
    if name==FINCH:
        cues=dict(duration=r['frames']>32000,count=n>=6,activity=x['active']>=50)
        cues.update({k+'_rule':multiple(v) for k,v in signals.items()})
        cues['composite']=sum(cues[v] for v in ['duration','count','neural_rule'])>=2
        return {k:labels(v) for k,v in cues.items()}
    length=np.median([q['length'] for q in x['notes']])
    peaks=np.array([q['center'] for q in x['notes']])
    consistency=np.std(peaks)/max(1.,np.mean(peaks))
    rate=n*1000/x['span']
    if name==CALL:
        return dict(timing='song' if n>=8 and rate>=1.5 else 'call',
            acoustic='song' if (n>=6 and consistency>.12 and rate>=1.) or (length>220 and x['active']>=55) else 'call')
    high=float(np.median(peaks))>4100
    brief=length<130
    close=x['mean']>.75
    return dict(acoustic=('nestling' if high and brief and close else 'juvenile' if high and close else 'adult'))
def assignment(data):
    ids=list(data)
    nxt={k:ids[(i+1)%len(ids)] for i,k in enumerate(ids)}
    bins=defaultdict(list)
    for k,item in data.items():bins[len(item['neural']['notes'])].append(k)
    partner={k:members[(i+1)%len(members)] for members in bins.values() for i,k in enumerate(members)}
    return nxt,partner

def build_inputs(name,rows,data):
    jobs={};guardrails={}
    assert list(rows)==list(data)
    assert len(set(r['prompt'] for r in rows.values()))==1
    jobs['prior']=message(next(iter(rows.values())))
    nxt,partner=assignment(data)
    for k,v in data.items():
        r=rows[k];guardrails[k]=rules(name,r,v)
        for mode in ARMS[name]:
            x=v.get(mode,v['neural'])
            if mode=='similarity':x=v['hidden']
            if mode=='wrong':x=data[nxt[k]]['neural']
            alt=data[partner[k]]['neural']
            jobs[k+'|'+mode]=message(r,x,mode,alt)
    diagnostics=dict(matrix_singletons=sum(k==p for k,p in partner.items()),
        full_identical=sum(rows[k]['audio']==rows[p]['audio'] for k,p in nxt.items()),
        matrix_identical=sum(rows[k]['audio']==rows[p]['audio'] for k,p in partner.items()))
    return jobs,guardrails,diagnostics

def generate():
    check(Z/'echo.sha256')
    for name in SETTINGS:
        rows=jread(Z/(name+'.json'))
        data=jread(Z/(name+'-echo.json'))
        dest=Z/'text'/name;dest.mkdir(exist_ok=True,parents=True)
        jobs,rules_out,diagnostics=build_inputs(name,rows,data)
        p=dest/'arithmetic.json'
        expected=dict(changes=diagnostics,rows=rules_out)
        if p.exists():assert jread(p)==expected
        else:save(p,expected,True)
        assert len(jobs)==1+len(rows)*len(ARMS[name])
        print(name,diagnostics,flush=True)
        freeze_jobs(dest,jobs,['zero/echo.sha256','zero/prepare.py',str(p.relative_to(ROOT))])
def test():
    from token_check import Vocabulary
    examples=jread(HOME/'echo-test.json')
    zlist=[r for i in [30,29] for r in jread(SUBSET/str(i)/'view.json')['rows'] if r['task'] in SETTINGS]
    with Vocabulary() as g:
        for name in SETTINGS:
            cases={r['key']:r for r in zlist if r['task']==name}
            data=examples if name==FINCH else {k:build(r) for k,r in cases.items()}
            jobs,control,diagnostics=build_inputs(name,cases,data)
            print(name,len(jobs),diagnostics)
            for letter in LAB[name] if name!=LIFE else 'ABC':g.token(letter)
            lengths=[len(g.toks(render(t['prompt'],t['system'],t['prefix']))) for t in jobs.values()]
            print('length',min(lengths),max(lengths),round(float(np.mean(lengths)),1))
            print('arithmetic',[(k,Counter(v[k] for v in control.values())) for k in next(iter(control.values()))])
            if name==FINCH:print(jobs[next(iter(cases))+'|neural']['prompt'])
if __name__=='__main__':
    if 'test' in sys.argv:test()
    else:generate()
