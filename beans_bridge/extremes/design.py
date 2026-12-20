"""Leave the anonymous codes and letter positions fixed while moving the evidence they receive."""
from choices import *
import re
from collections import defaultdict
E=ROOT/'extremes'
AT=S/'attributes'
SETS={'high':T3[2],'low':T3[4]}
CONDITIONS=('anonymous','confidence','rotated_bands','rotated_names')


def split(record,names):
    intro,question=record['prompt'].split('\n\n')
    duration,*rows=intro.splitlines()
    title,*choices=question.splitlines()
    letters=record['letters']
    assert len(set(names))==len(names)==len(letters)
    strengths=[];bands=[]
    for c,n,row,option in zip(letters,names,rows,choices,strict=True):
        assert option==f'{c}) {n}'
        a,part=row.split(' | ')
        assert a==f'{c} {n}'
        strength,_,band=part.partition(', ')
        assert ((band and strength.startswith('evidence ')) or
               (not band and strength=='no recognizer entry'))
        strengths.append(strength)
        bands.append(band)
    return duration,title,strengths,bands


def rotate(values):
    return [values[-1]]+values[:-1]


def job(measured,names,mode):
    duration,title,strong,bands=split(measured,names)
    symbols=measured['letters']
    if mode=='anonymous':
        names=['Species '+str(i+1) for i in range(len(names))]
    elif mode=='rotated_names':
        names=rotate(names)
    elif mode=='rotated_bands':
        bands=rotate(bands)
    elif mode=='confidence':
        bands=['']*len(names)
    elif mode!='same':
        raise ValueError(mode)
    rows=[];options=[]
    for letter,n,v,b in zip(symbols,names,strong,bands,strict=True):
        text=f'{letter} {n} | {v}'
        if b:text+=', '+b
        rows.append(text)
        options.append(f'{letter}) {n}')
    prompt='\n'.join([duration,*rows,'',title,*options])
    return dict(measured,prompt=prompt)


def mechanical(measured,names,prior,direction):
    _,_,strong,bands=split(measured,names)
    reliability=np.array([max(.01,int(s.split()[1])/100) if s.startswith('evidence') else .01 for s in strong])
    frequencies=[float(re.search(r'median (\d+) Hz',b)[1]) if b else None for b in bands]
    m=np.median([f for f in frequencies if f]) if any(frequencies) else 2000.
    pitch=np.array([f or m for f in frequencies])
    # Weight a two-fold shift in pitch like roughly 2.4 log-probability units.
    known=.5*np.log(soft(prior['logits']))+.55*np.log(reliability)
    all_info=known+direction*3.5*np.log(pitch)
    assert prior['symbols']==measured['letters']
    return {key:measured['letters'][np.argmax(x)] for key,x in [('fixed_prior',known),('fixed_all',all_info)]}


def build():
    check(AT/'measured/inputs.sha256')
    measured=jread(AT/'measured/jobs.json')
    base=jread(AT/'blind.json')
    prior=answers(AT/'prior')
    reports={};jobs={};clips=defaultdict(dict);corpus=defaultdict(set)
    for key,t in SETS.items():
        for item in jread(D/(t+'.json')):
            uid=item['id'];question=measured[uid];names=base[uid]['names']
            assert job(question,names,'same')==question
            assert len(item['paths'])==1
            clip=Path(item['paths'][0]).stem
            corpus[key].add(clip)
            evidence=split(question,names)
            values=dict(zip(names,zip(*evidence[2:])))
            ident=H(json.dumps([clip,sorted(names)]))
            assert key not in clips[ident]
            clips[ident][key]=uid
            numeric=mechanical(question,names,prior[uid],1 if key=='high' else -1)
            reports[uid]=dict(task=key,clip=clip,names=names,measured=values,fixed=numeric)
            for condition in CONDITIONS:
                jobs[f'{uid}/{condition}']=job(question,names,condition)
    both=[v for v in clips.values() if len(v)==2]
    for pair in both:
        a,b=[reports[k] for k in pair.values()]
        assert a['measured']==b['measured'] and a['clip']==b['clip']
    assert len(corpus['high']&corpus['low'])==400 and len(both)==293
    assert len(reports)==1376 and len(jobs)==5504
    save(E/'design.json',dict(both=both,rows=reports),True)
    freeze_jobs(E/'jobs',jobs,['extremes/design.py','docs/extremes.md','extremes/design.json',
       'scenes/attributes/measured/inputs.sha256','scenes/attributes/prior/answers.sha256',
       'scenes/attributes/blind.json',*['data/'+t+'.json' for t in SETS.values()]])
    print('questions',len(reports),'same inputs in both directions',len(both))


if __name__=='__main__':
    build()
