"""Ask about the actual reference positions, a counterfactual cyclic order, and the environment alone."""
from methods import *
from choices import task,freeze_jobs
MODES=['mixed','cycle','ambient','neural']
GUIDE=('Match one query recording to the reference recordings. The foreground evidence is noisy. '
       'Some recordings contain none of the candidates. Choose the single best supported reference or N if no reference is convincingly present. '
       'Reply with just its letter, or N.')
KEY=('Three frozen audio encoders compared the query with each example. Zero is similar to unrelated sounds, +1 is good evidence, '
    '+2 or higher is strong. Negative values indicate a worse match. An ambient match alone may result from recording location.')
TRACK=('These calls often form tonal lines. Compare their frequency trajectories, horizontal versus rising notes, closely spaced repetitions '
       'and simultaneous tones. They can be faint. A query with no clear tonal activity is likely background. '
       'Give strong clear trajectories priority over whole-recording similarities when they differ.')
def list_stats(x):
    if not x['events']:return 'No sustained tonal line.'
    line=[f"{x['duration']:.2f}s tonal, {x['parallel']:.2f}s simultaneous. Band center {x['center']} Hz. "
      f"Rising {round(100*x['rise'])}%, stable {round(100*x['flat'])}%."]
    for a in x['ridges'][:6]:
        path='→'.join(str(f) for f in a['hz'])
        line.append(f"{a['start']:.2f}-{a['stop']:.2f}s {path}Hz")
    return ' '.join(line)
def render(t,r,rec,mode,curves):
    n=SIZES[t]
    names=LETTERS[:n]
    ids=np.roll(np.arange(n),1 if mode=='cycle' else 0)
    paths=list(map(key,r['paths']))
    values=rec['scores']
    rows=[KEY]
    if mode=='ambient':
        view=['stationary']
        rows.append('Only background spectra are available. Use the most plausible correspondence, or N for a weak match.')
    else:
        view=['original','focused','stationary','change','focus_change']
        rows.append("Columns in order: whole recording, enhanced foreground, stationary background, acoustic change after removing foreground, "
                    "difference between enhanced foreground and background.")
    for label,i in zip(names,ids):
        rows.append(label+' | '+' '.join(f"{values[k][i]:+.2f}" for k in view))
    if t=='gibbon' and mode in ('mixed','cycle'):
        rows.append(TRACK)
        for label,i in zip(names,ids):rows.append(label+' | '+list_stats(curves[paths[i]]))
        if len(paths)>n+1:rows.append('Example of background | '+list_stats(curves[paths[-2]]))
        rows.append('Query | '+list_stats(curves[paths[-1]]))
    rows.append('Best match or none? Choose '+', '.join(names)+' or N.')
    return task('\n'.join(rows),names+'N',GUIDE)
def generate():
    check(FOCUS/'evidence.sha256')
    curves=jread(FOCUS/'matched.json')
    info=jread(FOCUS/'evidence.json')
    jobs={}
    for t in TYPES:
        for r in jread(D/(T4[t]+'.json')):
            i=r['id']
            for m in MODES:
                if t=='dcase' and m=='neural':continue
                jobs[i+'|'+m]=render(t,r,info[t][i],m,curves)
    assert len(jobs)==1400
    freeze_jobs(FOCUS/'glimmer',jobs,['salience/evidence.sha256','salience/matched.json','salience/evidence.json',
                                     'salience/prepare.py','salience/methods.py','docs/salience.md'])
if __name__=='__main__':generate()

