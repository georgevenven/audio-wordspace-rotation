"""Two supplementary, fully specified checks. Does relabeling preserve meaning?"""
from itertools import combinations,permutations
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from prompts import rank, read, SHARED, INSTRUCTIONS, FORMAT
from decode import check
PAIRS=list(combinations(range(4),2))
REORDERS=[p for p in permutations(range(4)) if all(i!=j for i,j in enumerate(p))]
TEXT="""Estimate how similar four described wildlife sounds would actually sound to a listener. For each case, rate the six pairs of descriptions in this exact order AB AC AD BC BD CD. Consider shared acoustic qualities rather than word overlap. Use a single digit per pair from 0 (completely different) through 9 (nearly identical). Calibrate scores within each case. Use only the descriptions.
Return exactly 72 lines, each containing the two-digit case ID, a space and six digits without separators. No other text.
"""


def build():
    prompts={'h47':SHARED+INSTRUCTIONS['links']+FORMAT,'a82':TEXT}
    order=[]
    for j,(rel,d) in enumerate(zip(read('relations.json'),read('descriptions.json'),strict=True)):
        s=' | '.join(k+' '+v for k,v in zip('ABCD',d))
        p=REORDERS[int(rank('relabel',rel['case']),16)%len(REORDERS)]
        order.append(list(p))
        vals=[round(1000*v) for v in rel['song']['cosine']]
        edges=[vals[PAIRS.index(tuple(sorted([p[i],p[k]])))] for i,k in PAIRS]
        assert sorted(edges)==sorted(vals) and edges!=vals
        prompts['h47']+=f'\n{j+1:02d} '+s+'\n'+' '.join(map(str,edges))+'\n'
        prompts['a82']+=f'{j+1:02d} '+s+'\n'
    return prompts,order


def main():
    for h in ['locked','replies','blind','joined']:
        check(h+'.sha256')
    vendor=ROOT.parent/'latent_trace/vendor'
    sys.path.insert(0,str(vendor))
    os.environ['TIKTOKEN_CACHE_DIR']=str(vendor/'cache')
    import tiktoken
    enc=tiktoken.get_encoding('o200k_base')
    texts,order=build()
    config=dict(new_to_old_zero_based=order,tokens={})
    for tag,txt in texts.items():
        (ROOT/'inputs'/f'{tag}.txt').write_text(txt)
        config['tokens'][tag]=len(enc.encode_ordinary(txt))
        print(tag,len(txt),config['tokens'][tag])
    (ROOT/'relabel.json').write_text(json.dumps(config,indent=1)+'\n')


if __name__=='__main__':
    main()
