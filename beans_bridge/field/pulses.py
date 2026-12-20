"""Interpret measured pulses by their meaning, returning the empty subset for no events."""
from base import *
from choices import task,freeze_jobs
from locate_events import family
F=FIELD/'pulse-jobs'
MAPPING={'A':[],'B':[0],'C':[1],'D':[2],'E':[0,1],'F':[0,2],'G':[1,2],'H':[0,1,2]}
CLASS={'none':[],'single':[0],'multiple':[1],'duet':[2]}
SYS="""Read four seconds of acoustic evidence. The animal of interest is the Hainan gibbon. Calls can be very faint among forest sounds. Single pulse means one distinct tonal note. A multiple pulse call contains several related notes. A duet has distinct parts from two animals, often simultaneous. A short spurious detection or steady unrelated background is possible. Do not double-count the parts of a single call as separate classes. Choose the most credible set, including None if there is insufficient evidence. Answer only its letter."""


def choice(question,v):
    lines=[question,'Choose the set.']
    if v is not None:
        lines+=['Track estimates. Pitch at thirds in Hz, time in seconds. Excess is above a local background criterion. A second simultaneous track may be a harmonic.',
          f"Active {v['duration']:.2f}s. Overlapping {v['parallel']:.2f}s. Center {v['center']} Hz. Spread {v['spread']} Hz."]
        for r in sorted(v['ridges'],key=lambda r:(-r['excess'],r['start']))[:10]:
            scale='/'.join(str(x) for x in r['hz'])
            lines.append(f"{r['start']:.2f}-{r['stop']:.2f} | {scale} | excess {r['excess']:.1f} | overlap {r['simultaneous']:.2f}s")
    for code,indices in MAPPING.items():
        names=', '.join(LABELS['gibbon'][i] for i in indices) or 'None'
        lines.append(f'{code}) {names}')
    return task('\n'.join(lines),list(MAPPING),SYS)


def direct(v):
    pred=CLASS[family(v)]
    strict=v['duration']>=.16 and 1080<=v['center']<=1820
    return dict(rule=pred,all_at_event=MAPPING['H'] if pred else [],strict=pred if strict else [],
                strict_all=MAPPING['H'] if strict else [])


def main():
    for lock in ['observations','wave','methods']:check(FIELD/(lock+'.sha256'))
    info=fileset('gibbon')
    question=next(iter(info.values()))['prompt']
    obs=jread(FIELD/'observations.json');wave=jread(FIELD/'wave.json')
    assert obs.keys()==wave.keys()==info.keys()
    jobs={'prior':choice(question,None)};record={}
    for k in info:
        record[k]={}
        for name,v in [*obs[k].items(),('wave',wave[k])]:
            record[k][name]=direct(v)
            if name in ['measured','wave'] and v['events']:
                jobs[name+'-'+k]=choice(question,v)
    dest=FIELD/'pulse-direct.json'
    save(dest,record,True)
    freeze_jobs(F,jobs,['field/base.py','field/observations.sha256','field/wave.sha256','field/methods.sha256',
                  'field/pulses.py','docs/field.md','docs/pulses.md','field/pulse-direct.json'])
    print('Total',len(info),'prompts by source',Counter(k.partition('-')[0] for k in jobs))


if __name__=='__main__':main()
