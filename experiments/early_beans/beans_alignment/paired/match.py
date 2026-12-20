"""Construct a two-recording, two-description diagnostic, separate from BEANS accuracy."""
from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT.parent)]
from score import parse_options
from prompts import profiles,ENC
from sample import rows,rank

CODES={'neural':'p21','reversed':'v81','mel':'h34','direct':'k75','combined':'w16'}
BASE="""Match two wildlife recordings to their descriptions. Each independent row gives two genuine descriptions A and B followed by acoustic evidence for recordings 1 and 2. One description belongs to each recording. Which description goes with recording 1? Use both recordings to decide the assignment. If 1 fits A and 2 fits B, answer A. If 1 fits B and 2 fits A, answer B. Use relative differences; evidence is approximate and field recordings may contain other sounds.
"""
SYN="""The named clues give the two closest synthetic sound families per recording, in order of similarity. Each reference name is followed by nominal frequency in Hz / similarity score x100. They are rough clues, not literal descriptions or direct pitch measurements.
"""
DIRECT="""The eight numbers per recording summarize its spectrogram. In order they are low, median, high dominant frequency in Hz (10th/50th/90th percentiles), tonal concentration percent (higher means purer), typical pitch movement over 48 ms (positive rises, negative falls, in hundredths of an octave), percent time active, number of energy bursts, median burst length in ms. Background and other animals can affect them.
"""
FORMAT="""Reply with exactly eight lines. Each must have the two-digit group number, a space, then exactly 12 uppercase A or B letters in row order with no spaces between letters. No explanations or other text.
"""
def create_pairs():
    data=json.loads((ROOT/'manifest.json').read_text())
    meta={r['id']:r for r in rows()}
    def description(i):
        r=meta[i]
        text,key=[s['content'] for s in r['messages']]
        return parse_options(text)['abcd'.index(key.lower().strip())]
    pairs=[]
    for src in ('xeno-canto','inaturalist'):
        ids=sorted([r['id'] for r in data if r['source']==src],key=lambda k:rank('pair-v1'+k))
        group=list(zip(ids[::2],ids[1::2]))
        group.sort(key=lambda x:rank('position-v1'+x[0]))
        for j,(one,two) in enumerate(group):
            a,b=sorted([one,two],key=lambda k:rank('words-v1'+k))
            assert description(a).lower()!=description(b).lower()
            x,y=(a,b) if j<24 else (b,a)
            pairs.append(dict(source=src,one=x,two=y,A=description(a),B=description(b),gold='A' if x==a else 'B'))
    pairs.sort(key=lambda p:rank('batch-v1'+p['one']))
    assert len(pairs)==96 and len({p[k] for p in pairs for k in ('one','two')})==192
    return pairs

def evidence():
    refs=np.load(ROOT.parent/'vectors.npz')
    test=np.load(ROOT/'vectors.npz')
    assert test['ids'].tolist()==[r['id'] for r in json.loads((ROOT/'manifest.json').read_text())]
    direct=json.loads((ROOT/'measurements.json').read_text())
    mapping={'direct':{k:' '.join(map(str,v)) for k,v in direct.items()}}
    for k in ('neural','mel'):
        tags,_=profiles(np.vstack([refs[k][:231],test[k]]))
        mapping[k]=dict(zip(test['ids'],tags,strict=True))
    mapping['combined']={i:mapping['direct'][i]+' ; '+mapping['neural'][i] for i in direct}
    return mapping

def build(pairs,tags,mode):
    prompt=BASE
    if mode in ('direct','combined'):prompt+=DIRECT
    if mode!='direct':prompt+=SYN
    prompt+=FORMAT
    source=tags['neural' if mode=='reversed' else mode]
    for i,p in enumerate(pairs):
        x,y=p['one'],p['two']
        if mode=='reversed':x,y=y,x
        if i%12==0:prompt+=f'\nGroup {i//12+1:02d}\n'
        prompt+=f"{i%12+1:02d} A) {p['A']} | B) {p['B']}\n1) {source[x]} | 2) {source[y]}\n"
    return prompt

def main():
    pairs=create_pairs()
    tags=evidence()
    (ROOT/'pairs.json').write_text(json.dumps(pairs,indent=1)+'\n')
    (ROOT/'evidence.json').write_text(json.dumps(tags,indent=1)+'\n')
    for mode,key in CODES.items():
        s=build(pairs,tags,mode)
        assert 'beans_next_' not in s and s.count('Group ')==8
        (ROOT/'inputs'/f'{key}.txt').write_text(s)
        print(mode,key,len(ENC.encode_ordinary(s)),len(s))
if __name__=='__main__':main()
