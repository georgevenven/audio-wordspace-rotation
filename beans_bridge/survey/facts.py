"""Ask only for approximate physical properties of named sources. No corpus or waveforms."""
from interpreter import *
FACT=A/'facts'
ANIMALS={
    'an arabiensis':'Anopheles arabiensis',
    'an gambiae ss':'Anopheles gambiae sensu stricto',
    'culex quinquefasciatus':'Culex quinquefasciatus',
    'culex pipiens complex':'Culex pipiens complex',
    'an funestus ss':'Anopheles funestus sensu stricto',
    'an squamosus':'Anopheles squamosus',
    'ma uniformis':'Mansonia uniformis',
    'an dirus':'Anopheles dirus',
    'ae aegypti':'Aedes aegypti',
    'an harrisoni':'Anopheles harrisoni',
    'an maculatus':'Anopheles maculatus',
    'an funestus sl':'Anopheles funestus sensu lato',
}
assert set(ANIMALS).union({'non-mosquito','others'})==set(vocabulary('humbugdb'))
WHICH={
    'carrier':('strongest frequency of the main tonal component','Hz',np.geomspace(20,16000,85)),
    'pulse':('rate of the fast regular pulses within an individual sound','pulses per second',np.geomspace(1,600,65)),
    'duration':('duration of one sound','milliseconds',np.geomspace(45,24000,57)),
    'wing':('fundamental wingbeat frequency during normal flight at room temperature','Hz',np.geomspace(80,2000,77)),
}
WHALS={'species':'a minke whale vocalization',
       'region':'the boing sound made by a common minke whale in the central North Pacific near Hawaii'}


def values(axis):
    units=WHICH[axis][1]
    magnitudes=sorted(set(round(x,1) if x<30 else int(round(x)) for x in WHICH[axis][2]))
    return [f'{x} {units}' for x in magnitudes]


def queries():
    bank={}
    for axis in ['carrier','pulse','duration']:
        bank[axis]=[(tag,desc) for tag,desc in WHALS.items()]
    bank['wing']=[(sex+str(j),f'an adult {word}{species} mosquito')
            for sex,word in [('adult',''),('female','female ')] for j,species in enumerate(ANIMALS.values())]
    return bank


def create():
    jobs={}
    for axis,pairs in queries().items():
        q=values(axis)
        for run in PASS:
            options=order(axis,run,q)
            menu='\n'.join(f'{n}) {a}' for n,a in zip(codes(q),options))
            for tag,what in pairs:
                prompt=('Which value is closest to the typical '+WHICH[axis][0]+' of '+what+'? '
                        'Select the nearest order of magnitude and then the closest available value.\n\n'+menu)
                jobs[f'{axis}/{run}/{tag}']=task(prompt,codes(q),
                        system='Use your knowledge of bioacoustics. Return only the three-digit option number.')
    assert len(jobs)==60
    freeze_jobs(FACT,jobs,['docs/carriers.md','survey/facts.py','survey/interpreter.py','survey/species.py'])


def decode():
    result={}
    raw=answers(FACT)
    for axis,pairs in queries().items():
        q=values(axis)
        vals=np.array([float(s.split()[0]) for s in q])
        for tag,what in pairs:
            logit=[]
            for run in PASS:
                options=order(axis,run,q)
                x=raw[f'{axis}/{run}/{tag}']
                assert x['symbols']==codes(q)
                logit.append(np.asarray(x['logits'])[[options.index(a) for a in q]])
            z=np.mean(logit,0)
            prob=soft(z)
            result.setdefault(tag,{})[axis]=dict(mode=float(vals[z.argmax()]),
                    median=float(vals[np.searchsorted(prob.cumsum(),.5)]),
                    geometric=float(np.exp(prob@np.log(vals))),grid=vals.tolist(),probability=prob.tolist())
    for k,axes in result.items():
        print(k,{axis:(v['mode'],round(v['geometric'],2)) for axis,v in axes.items()})
    p=A/'estimates.json'
    save(p,result,True)
    freeze(A/'estimates.sha256',[p,FACT/'answers.sha256',Path(__file__)])


if __name__=='__main__':
    import sys
    if 'decode' in sys.argv:decode()
    else:create()
