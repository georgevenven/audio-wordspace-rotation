"""Unsupervised lexical checks and descriptive subgroups chosen after the pilot."""
from pathlib import Path
import csv,json,re,sys
from collections import Counter
from math import log
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from score import parse_options
from sample import rows

def main():
    records=list(csv.DictReader((ROOT/'paired/text_predictions.csv').open()))
    options={r['id']:parse_options(r['messages'][0]['content']) for r in rows()}
    def tokens(s):return re.findall('[a-z]+',s.lower())
    freq_results={}
    for source in ('xeno-canto','inaturalist'):
        fit=[s for r in records if r['source']!=source for s in options[r['id']]]
        df=Counter(w for option in fit for w in set(tokens(option)))
        def value(s):
            return np.mean([log((len(fit)+1)/(df[w]+1)) for w in tokens(s)])
        test=[r for r in records if r['source']==source]
        n_hit=sum('ABCD'[np.argmax([value(s) for s in options[r['id']]])]==r['gold'] for r in test)
        freq_results[source]=dict(n=len(test),correct=n_hit)
    pairs=list(csv.DictReader((ROOT/'paired/assignments.csv').open()))
    groups={}
    for present in [True,False]:
        subset=[p for p in pairs if bool(re.search(r'\b(high|higher|low|lower|pitch|pitched)\b',p['A']+' '+p['B'],re.I))==present]
        groups['pitch words' if present else 'no pitch words']=dict(n=len(subset),
              neural_mean_correct=sum(int(p['both_hits']) for p in subset)/2,
              measurements_correct=sum(p['direct']==p['gold'] for p in subset))
    out=dict(rarity_on_other_source=freq_results,post_hoc_pitch_subsets=groups)
    (ROOT/'exploratory.json').write_text(json.dumps(out,indent=1)+'\n')
    print(out)
if __name__=='__main__':main()
