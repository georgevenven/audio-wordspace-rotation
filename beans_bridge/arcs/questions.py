"""Build text from continuous physical observations and optional SongMAE events."""
from choices import task,freeze_jobs
from common import *
from rules import *
from check_shapes import AR
from pathlib import Path
import sys

FIELD=ROOT/'field'
EX=AR/'examples'
OPEN=AR/'names'
CODES=[[],[0],[1],[2],[0,1],[0,2],[1,2],[0,1,2]]
LABELS='ABCDEFGH'
DETAIL="""Read the tonal tracks in four seconds of noisy Hainan forest sound. Decide what gibbon calls, if any, are present. Weak background chirps are common. The principal note is often a smooth rising whistle, sometimes nearly flat or truncated at a boundary. A second much steeper sweep soon after that note suggests multiple pulses. Sustained concurrent voices and a complex pitch pattern favor a duet. Do not count a partial or harmonic of one event as another class. The noise level of the contour search is about 8, or 9 for steep peaks. Larger values mean clearer evidence. Each track shows time in seconds, Hz, Hz per second and strength. Choose one legal answer by letter."""
ANONYMOUS=""" Figure out the distinctions from the supplied examples. Match contour and dynamics, allowing for different strength and background. Labels have no fixed meaning between questions."""


def describe(v,neural):
    rise,fast,flat,down,active,overlap,weak,faint=basics(v)
    output=[f'Near-flat {flat:.1f}, down {down:.1f}, rise {rise:.1f}, steep {fast:.1f}.',
        f'Strong tone {active:.2f}s, concurrent {overlap:.2f}s. Including faint tones {weak:.2f}s, concurrent {faint:.2f}s.']
    for name,minimum in [('rise',8.5),('steep',9.75)]:
        tones=[f"{p['time']:.2f}/{p['hz']}/{p['speed']}/{p['value']:.1f}" for p in v[name][:3] if p['value']>=minimum]
        if tones:output.append(name+' '+' '.join(tones))
    if neural is not None:
        n=neural['measured']
        output.append(f"Separate neural estimate {n['events']} tracks over {n['duration']:.2f}s, concurrent {n['parallel']:.2f}s.")
        for r in sorted(n['ridges'],key=lambda r:-r['excess'])[:3]:
            freq='/'.join(map(str,r['hz']))
            output.append(f"{r['start']:.2f} to {r['stop']:.2f}s, pitch {freq} Hz")
    return ' '.join(output)


def format_options(names):
    def label(indices):return ' and '.join(names[i] for i in indices) or 'None'
    return '\n'.join(c+') '+label(v) for c,v in zip(LABELS,CODES,strict=True))


def setup(where,jobs,details,dependencies):
    dest=AR/(where.name+'-rules.json')
    if dest.exists():assert jread(dest)==details
    else:save(dest,details,True)
    freeze_jobs(where,jobs,[*dependencies,'arcs/questions.py','arcs/shape.sha256','arcs/check.sha256',
        'arcs/'+dest.name,'docs/contours.md','docs/arcs.md'])


def examples():
    check(AR/'next.sha256')
    check(AR/'next_neural.sha256')
    obs=jread(AR/'next.json')
    signal=jread(AR/'next_neural.json')
    rows=jread(D/(T4['gibbon']+'.json'))
    jobs={};controls={}
    for row in rows:
        k=row['id']
        files=[Path(a).stem for a in row['paths']]
        r=files[:3];q=files[-1]
        env=files[3] if len(files)==5 else None
        base=[obs[f] for f in r]
        chosen=match(base,obs[q])
        controls[k]=dict(rule=chosen,every_label=[0,1,2] if chosen else [])
        for s in range(3):
            order=[(i+s)%3 for i in range(3)]
            alt=match([base[i] for i in order],obs[q])
            assert [order[i] for i in alt]==chosen
            for mode in ('joint','acoustic','missing'):
                if mode=='missing' and s:continue
                def text(f):
                    return describe(obs[f],signal[f] if mode!='acoustic' else None)
                lines=[c+' example. '+text(r[j]) for c,j in zip('ABC',order,strict=True)]
                if env:lines.append('Background example. '+text(env))
                lines.append('Query. '+(text(q) if mode!='missing' else 'Unavailable. Give your best guess.'))
                lines.extend(['Which examples occur in the query?',format_options('ABC')])
                jobs[f'{k}/{s}/{mode}']=task('\n'.join(lines),LABELS,DETAIL+ANONYMOUS)
    assert len(jobs)==1400
    setup(EX,jobs,controls,['arcs/next.sha256','arcs/next_neural.sha256'])


def admitted(v):
    # Fixed candidate screen used by both language arms.
    return decision(v,delta=-.75,plateau=True)!='none'


def names():
    check(AR/'zero.sha256');check(FIELD/'observations.sha256')
    obs=jread(AR/'zero.json')
    signal=jread(FIELD/'observations.json')
    meta=jread(ROOT/'zero/gibbons.json')
    assert obs.keys()==signal.keys()==meta.keys()
    cfg=jread(ROOT/'cache/zero/scorer/beans_zero/beans_zero_dataset_config.json')
    legal=next(r['labels'] for r in cfg['metadata']['components'] if r['name']=='gibbons')
    assert legal==['Single pulse gibbon call','Multiple pulse gibbon call','Gibbon duet','None']
    jobs={};controls={}
    def codes(name):
        return [] if name=='none' else [NAMES.index(name)]
    for k,v in obs.items():
        a=decision(v);b=decision(v,plateau=True)
        controls[k]=dict(shape=codes(a),flat=codes(b),sensitive=codes(decision(v,-.75)),
            specific=codes(decision(v,.75)),all_at_shape=[0,1,2] if a!='none' else [],screen=admitted(v))
        if admitted(v):
            for mode in ('joint','acoustic'):
                h=describe(v,signal[k] if mode=='joint' else None)
                lines=[meta[k]['prompt'],h,'Select a set.',format_options(legal)]
                jobs[k+'/'+mode]=task('\n'.join(lines),LABELS,DETAIL)
    print('Screen',len(jobs)//2,'admitted out of',len(obs))
    setup(OPEN,jobs,controls,['arcs/zero.sha256','field/observations.sha256','zero/release.sha256'])


if __name__=='__main__':
    for stage in sys.argv[1:]:
        {'examples':examples,'names':names}[stage]()
