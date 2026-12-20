"""Compile Glimmer's text-only answers into physical detectors and compare direct clip readings."""
import math
from facts import *
from table import *
from scipy.special import expit

O=A/'ocean'
DIRECT=CACHE.parent/'acoustic'
EVENT=CACHE.parent/'events'
SONIC=CACHE.parent/'sonic'
QUESTIONS=['watkins','hiceas','humbugdb']
WHALE=vocabulary('hiceas')[0]
MOSQUITO=vocabulary('humbugdb')
OCEAN_SOURCES=['docs/carriers.md','docs/ocean.md','docs/free-facts.md','survey/acoustic.py','survey/sonic.py',
     'survey/events.py','survey/ocean.py','survey/estimates.sha256','survey/facts.py','survey/ast_names.json',
     'survey/table.py','ridges/dictionary.sha256','bridge/song.py']


def read_evidence(sample=False):
    parts=[30,29] if sample else list(range(31))
    combined={}
    logs=[]
    if not sample:
        check(A/'features.sha256')
        check(A/'release.sha256')
    for i in parts:
        name=f'part-{i:02d}.json'
        folder=SUBSET/str(i)
        source=jread(folder/'view.json')
        info=jread(DIRECT/name)
        event=jread(EVENT/name)
        latent=jread(SONIC/name)
        assert info['source']==source['waveforms']==latent['waveforms']
        assert event['source']==latent['digest']==hashfile((SONIC/name).with_suffix('.npz'))
        assert info['sig']==H(''.join(hashfile(f) for f in [A/'acoustic.py',A/'encode.py',A/'collect.py']))
        assert latent['signature']==H(''.join(hashfile(f) for f in [A/'sonic.py',A/'encode.py',ROOT/'bridge/song.py',
                ROOT/'ridges/dictionary.sha256']))
        assert event['sig']==H(latent['signature']+hashfile(A/'events.py'))
        logs.append(dict(part=i,input=info['source'],waveform=hashfile(DIRECT/name),latent=latent['digest'],
                         event=hashfile(EVENT/name)))
        expected=set();expected_tones=set()
        for row in source['rows']:
            name=row['task']
            if name not in QUESTIONS:continue
            sid=signal_id(row)
            expected.add(sid)
            bundle=dict(wave=info['items'][sid])
            if name!='watkins':
                expected_tones.add(sid)
                bundle.update(event['items'][sid])
            combined[row['key']]=dict(task=name,signal=sid,measure=bundle)
        assert expected==set(info['items']) and expected_tones==set(event['items'])==set(latent['keys'])
    return combined,logs


def offer(task_name):
    names=order('ocean_'+task_name,PASS[0],vocabulary(task_name))
    menu='\n'.join(f'{i} {label}' for i,label in zip(codes(names),names))
    return menu,dict(zip(codes(names),names))


def marine(item):
    menu,mapping=offer('watkins')
    strength=item.get('tonal',0)
    points=item['distribution']
    title=('Which marine mammal best fits the short recording? The measurements are uncertain. '
        'Choose a single exact answer from the inventory below.\n'+menu+
        '\nObserved acoustic energy percentiles (5th to 95th) in Hz, short peak tracks in Hz '
        'with times and concentration, tonal concentration, number of impulses and interval quartiles in seconds.\n')
    lines=f"{points}\n{item['tones']}\n{round(strength,3)}, {item.get('peaks',0)}, {item['rhythm']}"
    return task(title+lines,list(mapping),system='Respond only with the three-digit code for the animal.')


def boing(lines,latent):
    units=('An audio encoder was tested against synthetic tones. Each record lists frequency in Hz, '
           'time in seconds, duration in seconds, strength of the change relative to background and '
           'three approximate local pitches in Hz. Response units are arbitrary. Larger means stronger.'
           if latent else
           'A narrowband detector measured frequency in Hz, time in seconds, duration in seconds, '
           'strength of the event above its background, two shorter and longer estimates, strongest sideband '
           'spacing in Hz and its prominence. A larger strength is a clearer tone.')
    prompt=('Is there a minke whale boing in this ten-second underwater recording near Hawaii? '
        'Other animals, ship noise and electronic tones are common. Use the typical carrier frequency '
        'and temporal properties. A detector always returns some peaks even when no whale calls. '
        'A) Minke whale   B) None\n'+units+'\n'+'\n'.join(str(v) for v in lines[:8]))
    return task(prompt,'AB',system='Reply only with the letter for the best interpretation.')


def wings(lines):
    menu,mapping=offer('humbugdb')
    prompt=('Which mosquito, if any, best matches the recording? Use typical adult flight sounds. '
        'The species names are conventional dataset abbreviations. The category others refers to other mosquitoes. '
        'The audio encoder was tested against a bank of synthetic tones. The strongest events list the possible '
        'fundamental in Hz, peak time and duration in seconds, and relative strength scores for the joint '
        'match, fundamental, second harmonic, and third harmonic. Higher is stronger. Some false tracks are common.\n'
        +menu+'\n'+'\n'.join(str(v) for v in lines))
    return task(prompt,list(mapping),system='Respond only with the most plausible three-digit code.')


def jobs(evidence):
    output={}
    for k,row in evidence.items():
        data=row['measure']
        if row['task']=='watkins':
            output[k]=marine(data['wave'])
        elif row['task']=='hiceas':
            output[k+'/wave']=boing(data['wave']['lines'],False)
            output[k+'/latent']=boing(data['latent'],True)
        elif row['task']=='humbugdb':
            output[k]=wings(data['latent'])
    return output


def estimate(rate,region=False):
    if rate=='reference':
        return [1400.,115.,2.6]
    paths={'grid':('estimates.json','mode'),'free':('free-estimates.json','estimate')}
    name,attr=paths[rate]
    d=jread(A/name)['region' if region else 'species']
    return [d['carrier'][attr],d['pulse'][attr],d['duration'][attr]/1000.]


def whale(levels,template,kind):
    hz,pulse,seconds=template
    threshold={'wave':6.8,'latent':.024,'mel':6.6}[kind]
    best=0.
    for candidate in levels:
        p,t,d,level=candidate[:4]
        if level<=0:continue
        # Primary cue is a narrow and persistent peak at the proposed carrier.
        distance=abs(math.log(p/max(1,hz)))
        if distance>.17:continue
        score=level/threshold*np.exp(-.5*(distance/.06)**2)
        score*=.88+.12*min(1.,d/max(.12,seconds/2))
        if kind=='wave':
            score*=1+.08*np.exp(-.5*((candidate[6]-pulse)/7.5)**2)
        best=max(best,score)
    return float(best)


@lru_cache(None)
def mosquito_centers(sex,goal):
    free=goal=='free'
    d=jread(A/('free-estimates.json' if free else 'estimates.json'))
    return [d[sex+str(i)]['wing'] for i in range(len(ANIMALS))]


def identify_wing(hz,method,sex):
    items=mosquito_centers(sex,method)
    if method=='free':
        separation=abs(np.log(hz/np.array([max(1,v['estimate']) for v in items])))
        if separation.min()>.30:return 'others'
        prob=-separation
    else:
        values=np.asarray(items[0]['grid'])
        kernel=np.exp(-.5*(np.log(hz/values)/.15)**2)
        prob=np.asarray([v['probability'] for v in items])@kernel
    chosen=max(range(len(items)),key=lambda i:(prob[i],rank('wing-tie',list(ANIMALS)[i])))
    return list(ANIMALS)[chosen]


def mosquito(lines,method,kind,sex='female'):
    pitch,at,duration,strength,one,two,three=lines[0][:7]
    threshold={'latent':.110,'mel':32.,'wave':24.}[kind]
    if pitch<280 or pitch>930 or strength<threshold:return 'non-mosquito'
    return identify_wing(pitch,method,sex)


def general_tags(data,partial):
    selection=list(x for x in data.values())
    # For the diagnostic on incomplete shards use only parts already checked in read_evidence.
    all_rows=releases(QUESTIONS,GENERAL,partial=partial)
    focus={r['signal'] for r in selection}
    present=[r for r in all_rows if signal_id(r) in focus]
    evidence={}
    for keys,features in batches(present,GENERAL,['logits','repeat']):
        p=expit(.55*features['logits']+.45*features['repeat'])
        cols=[AUDIOSET.index(tag) for tag in ('Whale vocalization','Mosquito')]
        evidence.update(dict(zip(keys,p[:,cols],strict=True)))
    assert focus==evidence.keys()
    return evidence


def prompts(table,partial):
    return {k:r['letters'][0] for k,r in jobs(table).items()} if partial else {k:r['top'] for k,r in answers(O).items()}


def collect_answers(partial=False):
    table=jread(O/'table.json') if not partial else read_evidence(True)[0]
    tags=general_tags(table,partial)
    generated=prompts(table,partial)
    keys={name:offer(name)[1] for name in ['watkins','humbugdb']}
    modes=['grid'] if partial else ['grid','free']
    templates={kind+('_region' if region else ''):estimate(kind,region) for kind in modes for region in [False,True]}
    templates.update(literature=estimate('reference'),shifted=[1960.,115.,2.6])
    groups=defaultdict(dict)
    for k,r in table.items():
        name=r['task'];obs=r['measure'];a,b=tags[r['signal']]
        if name=='watkins':
            result=dict(measured=keys[name][generated[k]])
        elif name=='hiceas':
            def outcome(v):
                return WHALE if v else 'None'
            result=dict(wave_read=outcome(generated[k+'/wave']=='A'),latent_read=outcome(generated[k+'/latent']=='A'),
                    generic=outcome(a>=.1),always=WHALE,never='None')
            for kind,events in obs.items():
                lines=events['lines'] if kind=='wave' else events
                for tag,reference in templates.items():
                    value=whale(lines,reference,kind)
                    result[kind+'_'+tag]=outcome(value>=1.)
        else:
            assert name=='humbugdb'
            result=dict(latent_read=keys[name][generated[k]])
            for kind,events in obs.items():
                lines=events['lines'] if kind=='wave' else events
                for method in modes:
                    for sex in ['adult','female']:
                        result['_'.join([kind,method,sex])]=mosquito(lines,method,kind,sex)
            result['generic']=identify_wing(obs['wave']['lines'][0][0],'grid','female') if b>=.1 else 'non-mosquito'
            result.update({'constant_'+str(j):item for j,item in enumerate(MOSQUITO)})
        assert set(result.values()).issubset(vocabulary(name))
        groups[name][k]=result
    return groups


def main(partial):
    table,sources=read_evidence(partial)
    q=jobs(table)
    print(len(table),'recordings',len(q),'language decisions')
    if partial:
        results=collect_answers(True)
        for tag,items in results.items():
            print(tag,len(items),len(next(iter(items.values()))),'conditions')
        return
    assert len(table)==3683 and len(q)==5168
    save(O/'table.json',table,True)
    save(O/'provenance.json',sources)
    freeze_jobs(O,q,[*OCEAN_SOURCES,'survey/ocean/table.json','survey/ocean/provenance.json',
        'survey/release.sha256','survey/features.sha256'])


if __name__=='__main__':main('test' in sys.argv)
