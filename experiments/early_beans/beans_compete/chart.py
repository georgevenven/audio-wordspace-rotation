"""Standalone chart generated from the released summaries."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
raw=json.loads((ROOT/'summary.json').read_text())
extra=json.loads((ROOT/'details.json').read_text())
for k in raw['matched'].values():
    k.pop('counts',None)
for k,v in extra['joint'].items():
    v.pop('counts',None)
    raw['matched'][k]=v
pitch=json.loads((ROOT/'pitch_matches.json').read_text())
raw['matched']['triplets']={
    'files':pitch['n'],'mass_per_class':len(pitch['triplets']),
    'accuracy':{k:v['accuracy'] for k,v in pitch['methods'].items()}}
data={k:raw[k] for k in ['methods','matched','strata','binary_bound','repeat']}
data["dates"]=json.loads((ROOT/"date_audit.json").read_text())
for m,c in data['methods'].items():
    for sub in list(c):
        if sub not in ['all','shared_608','absent_608']:
            del c[sub]
        else:
            for k in ['votes','complete','species_macro']:
                c[sub].pop(k,None)
text=(ROOT/'comparison.tpl').read_text().replace('%%DATA%%',json.dumps(data,separators=(',',':')))
(ROOT/'comparison.html').write_text(text)
