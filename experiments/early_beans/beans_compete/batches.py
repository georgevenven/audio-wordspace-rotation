"""Anonymous, label-free prompts for ranked identification."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
VENDOR=ROOT.parent/'latent_trace/vendor'
STANDARD=['Amphibia','Insecta','Mammalia']
NAMES={'Amphibia':'amphibian','Insecta':'insect','Mammalia':'mammal'}
EDITS={
    'B':'reverse the recording',
    'J':'shuffle the order of 50 millisecond pieces',
    'E':'flatten the loudness envelope',
    'L':'remove frequencies below 1 kHz',
    'M':'remove frequencies from 1 to 2 kHz',
    'N':'remove frequencies from 2 to 4 kHz',
    'X':'remove frequencies above 4 kHz',
}
ORDER=''.join(EDITS)
ARMS={
    'm42':('perch_full','perch',ORDER),
    'e93':('song_full','song',ORDER),
    'k68':('perch_pair','perch','BJ'),
    'v35':('direct','direct',''),
    'z81':('perch_bands','perch','LMNX'),
    'r16':('mel_full','mel',ORDER),
    'c79':('perch_timing','perch','BJE'),
    'a54':('perch_repeat','perch',ORDER),
}
INTRO="""Identify the foreground animal in each independent field recording, up to five seconds long. Exactly one of the following three categories is the target for each row. Background sounds and other animals may be present. Rank the categories by how well they fit the evidence for that row. There are no answer quotas.
"""
MEASURES="""Each letter and digit gives the size of the change in an audio embedding after editing the recording. A larger change suggests that the altered property matters to the sound. These are sensitivities, not direct measurements of pitch or loudness. A digit is a decile against the same edit on a fixed set of other field recordings. 0 is among the smallest 10 percent of changes and 9 among the largest 10 percent. Each column has its own scale.
"""
DIRECT="""Each row has eight measurements in this order. The 10th, 50th and 90th percentiles of the dominant frequency in Hz, tonal concentration percent (higher means purer), pitch change over 48 milliseconds in hundredths of an octave (positive means rising), percent of frames active, count of energy bursts, and median burst duration in milliseconds. They can reflect background sounds.
"""
OUTPUT="""Return exactly 27 lines. On each line write the two-digit group ID followed by exactly ten space-separated three-digit rankings, one ranking for each recording in row order. Each ranking must contain 1, 2 and 3 exactly once. The first digit is your most likely category. The second is your next choice. The last is least likely. No explanations, headings or other text.
"""

def prompt(data,arm):
    name,encoder,letters=arm
    idx=list(range(len(data)))
    codes=STANDARD.copy()
    if name=='perch_repeat':
        codes=[STANDARD[2],STANDARD[0],STANDARD[1]]
        idx.sort(key=lambda i:sha256(('reorder-v1/'+data[i]['path']).encode()).hexdigest())
    s=INTRO+''.join(f'{i} {NAMES[k]}\n' for i,k in enumerate(codes,1))
    s+=MEASURES+''.join(k+' '+EDITS[k]+'\n' for k in letters) if letters else DIRECT
    s+=OUTPUT
    for j,i in enumerate(idx):
        if j%10==0:
            s+=f'\nGroup {j//10+1:02d}\n'
        r=data[i]
        if encoder=='direct':
            x=' '.join(map(str,r['direct']))
        else:
            x=' '.join(k+r[encoder][ORDER.index(k)] for k in letters)
        s+=f'{j%10+1}  {x}\n'
    assert len(data)==270 and not any(k in s.lower() for k in ('beans','perch','songmae','mel ','inaturalist','xeno-canto','.wav','audio/'))
    return s,dict(method=name,encoder=encoder,columns=letters,codes=codes,order=idx,characters=len(s))

def main():
    sys.path.insert(0,str(VENDOR))
    os.environ['TIKTOKEN_CACHE_DIR']=str(VENDOR/'cache')
    import tiktoken
    enc=tiktoken.get_encoding('o200k_base')
    data=json.loads((ROOT/'evidence.json').read_text())
    out={}
    for tag,arm in ARMS.items():
        text,info=prompt(data,arm)
        (ROOT/'inputs'/f'{tag}.txt').write_text(text)
        info['tokens']=len(enc.encode_ordinary(text))
        print(tag,info['method'],info['columns'],info['tokens'])
        out[tag]=info
    print('total input tokens',sum(r['tokens'] for r in out.values()))
    (ROOT/'batches.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':
    main()
