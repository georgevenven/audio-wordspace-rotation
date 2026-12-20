"""Produce one fixed blind prompt per condition using the same row order and questions."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json,sys

HERE=Path(__file__).resolve().parent
CODES={'neural':'m47','swapped':'r16','direct':'c29','combined':'w83','mel':'h54'}
TASKS=['bird-presence','amphibian-presence']
Q=['Is there a bird vocalizing in this recording?', 'Is there a frog or amphibian vocalizing in this recording?']
BASE="""Identify animal vocalizations in field recordings. Each row represents one independent recording of up to 10 seconds. Use the supplied acoustic evidence for that row and your general knowledge. Decide whether you would hear the animal asked about in the group question. There may be other animals or background sounds. Make the best yes or no decision for each row. The question changes after group 20.
"""
REFERENCES="""The two named clues for a recording are its closest synthetic sound families, most similar first. The numbers after each family give the reference frequency in Hz / similarity times 100. Higher similarity means a closer match. Frequencies are approximate reference values, not measured pitches. These clues describe the sound imperfectly and do not identify the animal directly.
"""
RAW="""The eight numbers for each recording summarize its spectrogram. In order they are the 10th, 50th and 90th percentiles of the dominant frequency in Hz, tonal concentration percent (higher is purer), typical pitch movement over 48 ms in hundredths of an octave (positive rises), percent time active, energy burst count, and median burst length in ms. Background sounds can affect the measurements.
"""
FORMAT="""Give exactly 40 lines, one per numbered group in order. Start each line with its two-digit group number. Then give ten binary answers in row order as two blocks of five digits separated by a space. The first five digits answer rows 1 to 5. The next five answer rows 6 to 10. Use 1 for Yes, 0 for No. No explanations, headings or extra lines.
"""
def donor_indices(rows):
    order=list(range(len(rows)))
    for task in TASKS:
        for src in ['inaturalist','xeno-canto']:
            ix=[i for i,r in enumerate(rows) if r['source']==src and r['task']==task]
            ix.sort(key=lambda i:sha256(('exchange-1/'+rows[i]['id']).encode()).hexdigest())
            for a,b in zip(ix[::2],ix[1::2],strict=True):
                order[a],order[b]=b,a
    assert all(i!=j and order[j]==i for i,j in enumerate(order))
    return order

def payloads(rows,cards):
    assert len(rows)==len(cards)==400 and all(r['id']==c['id'] for r,c in zip(rows,cards))
    swap=donor_indices(rows)
    values={k:[r[k] for r in cards] for k in ('direct','mel','neural')}
    values['swapped']=[cards[j]['neural'] for j in swap]
    values['combined']=[r['direct']+' | '+r['neural'] if r['direct']!='digital silence' else r['direct'] for r in cards]
    assert Counter(values['neural'])==Counter(values['swapped'])
    prompts={}
    for arm in CODES:
        out=BASE
        if arm in ['direct','combined']:out+=RAW
        if arm!='direct':out+=REFERENCES
        out+=FORMAT
        for i,row in enumerate(rows):
            assert row['task']==TASKS[i//200]
            if i%10==0:out+=f'\nGroup {i//10+1:02d}   {Q[i//200]}\n'
            out+=f'{i%10+1} '+values[arm][i]+'\n'
        assert 'beans_next' not in out and out.count('Group ')==40
        prompts[arm]=out
    return prompts,swap

def main():
    sys.path.insert(0,str(HERE.parent/'latent_trace'))
    from evaluate import ENC
    rows=json.loads((HERE/'manifest.json').read_text())
    cards=json.loads((HERE/'cards.json').read_text())
    prompts,order=payloads(rows,cards)
    (HERE/'donors.json').write_text(json.dumps(order)+'\n')
    for arm,key in CODES.items():
        (HERE/'inputs'/f'{key}.txt').write_text(prompts[arm])
        print(arm,key,len(ENC.encode_ordinary(prompts[arm])),len(prompts[arm]))
    print('unchanged after swap',sum(r['neural']==cards[j]['neural'] for r,j in zip(cards,order)))
if __name__=='__main__':main()
