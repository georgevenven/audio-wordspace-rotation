"""Render-control questions. One description per job and no audio or answer records."""
from common import *
from choices import task,freeze_jobs
import sys
sys.path.insert(0,str(OFFICIAL))
from beans_next.post_process.answers import question_options

K=ROOT/'sketch'
STUDIES={'crow':'crow-description','other':'t1-description-mcq','zebra':'zebra-description'}
ASK={
    'span':('From first onset to final offset, how long is one entire example, including any described sequence? If duration is unspecified, estimate.',
            ['40 ms','90 ms','160 ms','280 ms','450 ms','700 ms','1.1 seconds','2 seconds']),
    'peak':('Where is the strongest spectral energy? Use peak, not necessarily fundamental. Choose a representative value.',
            ['250 Hz','400 Hz','650 Hz','1000 Hz','1500 Hz','2200 Hz','3400 Hz','5200 Hz']),
    'spacing':('If there is a stack of harmonics, what is the most plausible spacing or fundamental? For pure tones choose the tone frequency. For noise give a central frequency.',
            ['90 Hz','170 Hz','260 Hz','400 Hz','600 Hz','900 Hz','1300 Hz','2000 Hz']),
    'texture':('Choose one sound source to approximate this timbre.',
            ['pure tone or clean whistle','pronounced harmonic stack','slightly noisy or nasal harmonics',
             'rough and buzzy','a diffuse wash of noise, no harmonics','a sharp percussive or explosive transient',
             'a resonant narrow band of noise without a harmonic series']),
    'pattern':('Which arrangement of notes should play in the specified span?',
            ['one sustained or solitary sound','brief first note then longer note','longer first then brief accent',
             'two similar length notes','regular string of 3 to 6 notes','many fast notes or pulses','irregular group of notes']),
    'bend':('How does the main frequency change through the sound?',
            ['approximately level','glides down','glides up','rises then falls','falls then rises','steps up between notes',
             'steps down between notes','warbles or changes irregularly']),
    'am':('What level of amplitude modulation should apply within a note, excluding separate note onsets?',
          ['smooth with minimal modulation','slow undulation around 5 Hz','pronounced pulsing around 18 Hz',
           'strong trill around 35 Hz','very rapid, buzzy vibration near 90 Hz'])}

def profile(domain,s):
    context='crow call' if domain=='crow' else 'animal vocalization'
    return rank('program/'+context,s)[:24],dict(source=context,text=s)
def instructions(src,what):
    field,items=ASK[what]
    prompt=('Recreate this '+src['source']+' with a sound synthesizer. Choose the most plausible setting from the menu. '
            'Use explicit measurements when available. Estimate unspecified properties from the description.\n'
            'Description: '+src['text']+'\n'+field+'\n')
    letters='ABCDEFGH'[:len(items)]
    menu='\n'.join(f'{a}) {b}' for a,b in zip(letters,items,strict=True))
    return task(prompt+menu+'\nAnswer with just the letter.',symbols=letters)
def fixed(path,data):
    if path.exists():assert jread(path)==data
    else:save(path,data,True)
def main():
    catalog={};study={}
    for domain,name in STUDIES.items():
        study[domain]={}
        for r in jread(D/(name+'.json')):
            opts=question_options(r)
            assert set(opts)==set('abcd')
            keys=[]
            for letter in 'abcd':
                k,src=profile(domain,opts[letter])
                assert catalog.setdefault(k,src)==src
                keys.append(k)
            assert len(set(keys))==4
            study[domain][r['id']]=dict(options=keys,sound=Path(r['paths'][0]).stem)
    fixed(K/'catalog.json',catalog)
    fixed(K/'questions.json',study)
    jobs={k+'/'+attr:instructions(src,attr) for k,src in sorted(catalog.items()) for attr in ASK}
    shared=['docs/sketch.md','sketch/questions.json','sketch/catalog.json','sketch/translate.py','bridge/choices.py']
    freeze_jobs(K/'programs',jobs,shared)
    print('phrases',len(catalog),Counter(x['source'] for x in catalog.values()))
if __name__=='__main__':main()
