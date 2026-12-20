"""A post-hoc frequency sensitivity rule on the bird and amphibian questions only."""
from pathlib import Path
import csv, json
import numpy as np

root = Path(__file__).resolve().parent
with (root/'scored.csv').open() as f:
    rows = list(csv.DictReader(f))[:240]
y = np.array([int(r['gold']) for r in rows])
sign = np.repeat([1,-1],120)
assert all(r['task']==('bird-presence' if i<120 else 'amphibian-presence') for i,r in enumerate(rows))

def metrics(x):
    # Only ranking is compared so there is no fitted threshold or tie preference.
    auc = []
    for t in [1,-1]:
        a = x[(y==1)&(sign==t)]
        b = x[(y==0)&(sign==t)]
        assert len(a)==len(b)==60
        u = a[:,None]-b[None,:]
        auc.append(float(np.mean((u>0)+.5*(u==0))))
    return dict(birds=auc[0],amphibians=auc[1],mean=float(np.mean(auc)))

out = {}
for enc in ['perch','song','mel']:
    with np.load(root/'state'/(enc+'.npz')) as z:
        bands = z['B'][:240,4:]
        out[enc+'_band_rule'] = metrics(sign * (bands[:,2:].sum(1)-bands[:,:2].sum(1)))
    if enc != 'mel':
        out[enc+'_astra_edits'] = metrics(np.array([int(r[enc+'_c_rating']) for r in rows]))
out['dominant_hz'] = metrics(sign*np.array([f['direct'][1] for f in json.loads((root/'facts.json').read_text())[:240]]))
out['astra_direct'] = metrics(np.array([int(r['direct_rating']) for r in rows]))
(root/'band_rule.json').write_text(json.dumps(out,indent=1)+'\n')
for k,v in out.items():
    print(k,np.round(list(v.values()),3))
