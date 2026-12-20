"""Create matched blind BEANS-Next batches without opening the answer key."""
import json
import sys
from hashlib import sha256
from pathlib import Path
from collections import Counter
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT.parent/'latent_trace')]
from anchors import KINDS,HZ,similarity
from evaluate import ENC

ARMS = {'text':'b37', 'neural':'d24','wrong':'a61','mel':'f59'}
BASE="""You are answering 144 independent multiple choice questions about wildlife recordings. For each row choose exactly one of the offered options. Use the wording and your general knowledge. The distractors can sound plausible.
"""
DETAIL="""Each row also gives two nearest synthetic sound families in descending order of acoustic similarity to that clip. The number after a family is its reference frequency in Hz. The integer after / is similarity x 100, higher is closer. These are rough acoustic clues, not measured pitches, literal descriptions, or an exhaustive list. A clip may include several sounds and environmental noise. Consider the clues in context when choosing the best answer.
"""
FORMAT="""Return exactly 12 lines. Each line must contain the indicated group number followed by a space and 12 uppercase answer letters in the order listed, with no spaces between letters. No explanations. Do not omit any groups. Groups 01-08 use A through D. Groups 09-12 use A through C.
"""
def records():
    return sum((json.loads((ROOT/f).read_text()) for f in ('manifest.json','behavior.json')),[])

def assign(rows):
    # Disjoint pairs within source and task. Both the text and profile distributions are preserved.
    order=list(range(len(rows)))
    for lo,hi in [(0,96),(96,144)]:
        for src in ['xeno-canto','inaturalist']:
            idx=[i for i in range(lo,hi) if rows[i]['source']==src]
            idx.sort(key=lambda i:sha256(('swap-v1'+rows[i]['id']).encode()).hexdigest())
            assert len(idx)%2==0
            for a,b in zip(idx[::2],idx[1::2]):
                order[a],order[b]=b,a
    assert all(i!=j and order[j]==i and rows[i]['path']!=rows[j]['path'] for i,j in enumerate(order))
    return order

def profiles(x):
    m=len(KINDS)*len(HZ)
    s=similarity(x[:2*m],x[2*m:])
    best=s.argmax(axis=1)%m
    hold=best[:m]
    test=np.arange(m)
    checks=dict(family=int((hold//len(HZ)==test//len(HZ)).sum()),
                band=int((hold%len(HZ)==test%len(HZ)).sum()),n=m)
    scores=s[m:].reshape(-1,2,len(KINDS),len(HZ)).max(axis=1)
    out=[]
    for row in scores:
        top=np.argsort(-row.max(axis=1))[:2]
        out.append(' + '.join(f'{KINDS[k]} {HZ[row[k].argmax()]}/{round(100*row[k].max())}' for k in top))
    return out,checks

def build(data,tags):
    prompt=BASE+(DETAIL if tags else 'No acoustic information is available in this batch. Make your best estimate from the questions and choices alone.\n')+FORMAT
    for i,r in enumerate(data):
        if i==0:prompt+='\nWhich option best describes the vocalization in each recording?\n'
        if i==96:prompt+='\nChoose the best answer to each behavior question.\n'
        if i%12==0:prompt+=f'\nGroup {i//12+1:02d}\n'
        pre=tags[i]+' | ' if tags else ''
        prompt+=f'{i%12+1:02d} {pre}'+r['options']+'\n'
    return prompt

def main():
    data=records()
    assert len(data)==len({r['path'] for r in data})==144
    z=np.load(ROOT/'vectors.npz')
    t=np.load(ROOT/'behavior.npz')
    assert list(z['ids'])+list(t['ids'])==[r['id'] for r in data]
    assert list(z['kinds'])==list(KINDS) and list(z['hz'])==HZ
    tags={'text':None}
    audit={}
    for mode in ('neural','mel'):
        tags[mode],audit[mode]=profiles(np.vstack([z[mode],t[mode]]))
    donors=assign(data)
    tags['wrong']=[tags['neural'][j] for j in donors]
    assert Counter(tags['wrong'])==Counter(tags['neural'])
    print('identical rounded profiles in swap',sum(a==b for a,b in zip(tags['wrong'],tags['neural'])))
    cards=[dict(id=r['id'],donor=data[j]['id'],neural=tags['neural'][i],mel=tags['mel'][i],
                wrong=tags['wrong'][i]) for i,(r,j) in enumerate(zip(data,donors))]
    (ROOT/'profiles.json').write_text(json.dumps(cards,indent=1)+'\n')
    (ROOT/'synthetic.json').write_text(json.dumps(audit,indent=1)+'\n')
    print(audit)
    for arm,key in ARMS.items():
        payload=build(data,tags[arm])
        assert payload.count('Group ')==12 and all(payload.count(r['options'])>=1 for r in data)
        (ROOT/'inputs'/f'{key}.txt').write_text(payload)
        print(arm,key,len(ENC.encode_ordinary(payload)),len(payload))
if __name__=='__main__':main()
