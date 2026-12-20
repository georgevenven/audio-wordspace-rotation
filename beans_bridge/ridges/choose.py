"""Choose a frequency from alternative blind readings. The response letter is mapped back to Hz."""
from common import *
from choices import task,freeze_jobs
import statistics
G=ROOT/'ridges'
F0=['f0-mean-heldout-taxa','f0-mean-seen-taxa']
SYSTEM="""One recording. Estimate its mean fundamental frequency in Hz using evidence from the vocalization. A dominant ridge can follow an overtone. A weak extra harmonic match can also cause a false subharmonic estimate. Favor an isolated, coherent whistle when present. A harmonic estimate with support near its proposed fundamental can be useful for richer sounds. The ungated harmonic test often divides pure tones. Peaks at the edges may be background. Compare evidence from the same recording, then pick a single candidate. Respond with its letter only."""
METHODS={'displacement':'Dominant ridge','blocks':'Alternative frequency blocks',
         'supported':'Harmonics with fundamental support','harmonic':'Ungated harmonic test',
         'fourier':'Direct fine spectrum'}


def brief(label,v):
    return (f"{label} | {v['value']} Hz | spread {v['low']}-{v['high']} Hz"
            f" | active {v['coverage']:.2f} | coherent {v['stable']:.2f}")


def selection(readings,track):
    text=['Mean frequency estimate, central range, active time fraction, mass near the typical pitch.']
    choices=[]
    for key,name in METHODS.items():
        if key=='fourier' and track is None:break
        text.append(brief(name,readings[key]))
        choices.append(readings[key]['value'])
    if track is not None:
        text.append(f"Independent pitch network over four speeds | {track['value']} Hz | spread {track['low']}-{track['high']} Hz | strong {track['coverage']:.2f} | coherent {track['stable']:.2f}")
        choices.append(track['value'])
    values=sorted(set(choices),key=lambda x:rank('pitch-selection-v2',x))
    mapping=dict(zip('ABCDEF',values))
    text.append('Choose the best estimate for mean F0.')
    text.append('  '.join(f'{key}) {x} Hz' for key,x in mapping.items()))
    return task('\n'.join(text),list(mapping),SYSTEM),mapping


def main():
    check(G/'readings.sha256');check(ROOT/'pitch/runs/selector/inputs.sha256')
    measurements=jread(G/'readings.json');prior=jread(ROOT/'pitch/estimates.json')
    assert len(set(measurements))==2656 and measurements.keys()==prior.keys()
    jobs={};options={};direct={}
    for key,evidence in measurements.items():
        for mode in ['hidden','mixed']:
            q=key+'-'+mode
            t=prior[key]['tracked'] if mode=='mixed' else None
            jobs[q],options[q]=selection(evidence,t)
        d={name:value['value'] for name,value in evidence.items()}
        d['hidden_rule']=statistics.median([d['displacement'],d['blocks'],d['supported']])
        d['mixed_rule']=statistics.median([d['displacement'],d['fourier'],d['supported']])
        direct[key]=d
    save(G/'options.json',options,True);save(G/'direct.json',direct,True)
    freeze_jobs(G/'question',jobs,['ridges/choose.py','ridges/readings.sha256','ridges/options.json',
         'ridges/direct.json','pitch/estimates.json','docs/ridges-selection.md',*['data/'+t+'.json' for t in F0]])


if __name__=='__main__':main()
