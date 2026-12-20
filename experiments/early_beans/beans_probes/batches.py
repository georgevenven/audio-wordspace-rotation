"""Anonymous numeric prompts. Do not load test metadata, earlier decisions or answers."""
from pathlib import Path
from hashlib import sha256
import os,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
sys.path.insert(0,str(BASE/'latent_trace/vendor'))
os.environ['TIKTOKEN_CACHE_DIR']=str(BASE/'latent_trace/vendor/cache')
import tiktoken
ENC=tiktoken.get_encoding('o200k_base')
TASKS=['bird-presence','amphibian-presence','insect-presence','mammal-presence']
QUESTIONS=['Is there a bird vocalizing in this recording?', 'Is there a frog or amphibian vocalizing in this recording?',
           'Does this recording contain insect sounds?', 'Does this recording contain mammal vocalizations?']
ARMS={'v41':('song','A'),'f62':('song','B'),'r19':('song','AB'),'n54':('perch','A'),'p37':('perch','B'),'k83':('perch','AB'),'b26':('mel','AB'),'x75':('direct','raw')}
INTRO="""Judge animal presence in independent field recordings from the acoustic evidence below. Each row describes one recording, up to five seconds. Give your best judgment about the foreground animal for the question above that row. Other animals and noise can occur. Consider the full pattern of clues. The estimates are imperfect and overlapping across animal groups. No answer quotas.
"""
SCALES="""Each letter followed by a digit gives a relative acoustic score. The digit is a decile against a fixed pool of other field recordings. 0 means among the lowest 10 percent, 9 among the highest 10 percent. Each column uses its own scale.
"""
DIRECTIONS="""DIRECTION scores show where the recording's audio embedding lies along contrasts from synthetic pairs. They are approximate tendencies. The left and right ends below are the meanings of lower and higher scores, respectively.
H low to high pitch register
T noisy to tonal or clear
K single tone to many harmonic overtones
U falling to rising within-note contour
V fixed pitch across notes to varied pitches across notes
F slow to rapid pulse repetition
R irregular to regular beat timing
S long sustained notes to short separated notes
"""
CHANGES="""EDIT scores show how much the audio embedding changes under each edit. A larger score means the edit had an unusually large effect, suggesting the removed or altered sound property may matter. These are sensitivities, not direct measurements of pitch or loudness.
B reverse the recording
J jumble the order of 50 millisecond pieces
E flatten the loudness envelope
P shift pitch up 20 percent
L remove frequencies below 1 kHz
M remove frequencies from 1 to 2 kHz
N remove frequencies from 2 to 4 kHz
X remove frequencies above 4 kHz
"""
DIRECT="""Each row has eight measurements in this order. The 10th, 50th and 90th percentiles of the dominant frequency in Hz, tonal concentration percent (higher means purer), pitch change over 48 milliseconds in hundredths of an octave (positive means rising), percent of frames active, count of energy bursts, and median burst duration in milliseconds. They can reflect background sounds.
"""
FORMAT="""Your answer must have exactly 48 lines. For each numbered group give its two-digit group ID and exactly ten single-digit judgments in row order, as two blocks of five digits separated by a space. Use 0 through 9 for likelihood. 0 is very confident No, 4 leans No, 5 leans Yes, 9 is very confident Yes. Use the intermediate digits for intermediate evidence. Each group has a single question and ten recordings. The question changes every twelve groups. No headings, prose or extra lines.
"""
def read(p):return json.loads(p.read_text())
def row(z,i,mode):
    return ' | '.join(' '.join(f'{letter}{digit}' for letter,digit in zip(letters,z[key][i],strict=True))
                      for key,letters in [('A','HTKUVFRS'),('B','BJEPLMNX')] if key in mode)
def generate():
    q=read(ROOT/'manifest.json')
    f=read(ROOT/'facts.json')
    assert len(q)==480 and len(f)==608 and all(r['path']==v['path'] for r,v in zip(q,f))
    result={}
    for tag,(key,mode) in ARMS.items():
        if key!='direct':
            with np.load(ROOT/'state'/f'{key}.npz') as z:data={a:z[a] for a in mode}
        intro=INTRO
        if mode=='raw':intro+=DIRECT
        else:
            intro+=SCALES
            if 'A' in mode:intro+=DIRECTIONS
            if 'B' in mode:intro+=CHANGES
        prompt=intro+FORMAT
        for i,v in enumerate(q):
            t=i//120
            assert v['task']==TASKS[t]
            if i%10==0:prompt+=f'\nGroup {i//10+1:02}  {QUESTIONS[t]}\n'
            if f[i]['silent']:evidence='digital silence'
            elif key=='direct':evidence=' '.join(map(str,f[i]['direct']))
            else:evidence=row(data,i,mode)
            prompt+=f'{i%10+1}  {evidence}\n'
        assert all(token not in prompt.lower() for token in ['inaturalist','beans_next','perch','songmae','xeno-canto','.wav'])
        result[tag]=prompt
    return result
if __name__=='__main__':
    text=generate()
    details={}
    for tag,out in text.items():
        n=len(ENC.encode_ordinary(out))
        details[tag]=dict(encoder=ARMS[tag][0],mode=ARMS[tag][1],tokens=n,characters=len(out))
        (ROOT/'inputs'/(tag+'.txt')).write_text(out)
        print(tag,ARMS[tag],n,'estimated tokens',len(out),'characters')
    (ROOT/'batches.json').write_text(json.dumps(details,indent=1)+'\n')
