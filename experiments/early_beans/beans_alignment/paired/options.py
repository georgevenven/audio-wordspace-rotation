"""Held-out text-only diagnostic. Change both row order and choice order."""
from pathlib import Path
import sys,json
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parent.parent/'latent_trace')]
from score import parse_options
from sample import rows,rank
from evaluate import ENC

def make():
    data=json.loads((HERE/'manifest.json').read_text())
    prompts={r['id']:r['messages'][0]['content'] for r in rows()}
    data.sort(key=lambda r:rank('textcheck-v1'+r['id']))
    prompt="""You are answering 192 independent multiple choice questions about wildlife recordings. Which option best describes the vocalization in each recording? No acoustic information is available. Make your best estimate from the questions and choices alone. The distractors can sound plausible.
Return exactly 16 lines. Each line must contain the indicated group number followed by a space and 12 uppercase answer letters (A through D) in the order listed, with no spaces between letters. No explanations. Do not omit any groups.
"""
    mapping=[]
    for i,r in enumerate(data):
        opts=parse_options(prompts[r['id']])
        assert len(opts)==4
        order=sorted(range(4),key=lambda j:rank('options-v1'+r['id']+str(j)))
        mapping.append(dict(id=r['id'],order=order))
        if i%12==0:prompt+=f'\nGroup {i//12+1:02d}\n'
        prompt+=f'{i%12+1:02d} '+', '.join(f'{letter}) {opts[j]}' for letter,j in zip('abcd',order))+'\n'
    return prompt,mapping

if __name__=='__main__':
    p,m=make()
    (HERE/'inputs'/'e02.txt').write_text(p)
    (HERE/'options.json').write_text(json.dumps(m,indent=1)+'\n')
    print(len(ENC.encode_ordinary(p)),len(p),len(m))
