"""Check the saved features independently, and measure two post-hoc transfer diagnostics."""
from pathlib import Path
from hashlib import sha256
import csv
import json
import sys

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'beans_alignment/paired'))
from measurements import describe

def source(i, enc):
    prefix = 'p' if enc == 'perch' else 's'
    with np.load(ROOT/'outputs'/f'{prefix}{i}.npz') as z:
        a = z[enc].astype(float)
        return (a[:,None,:] if enc == 'perch' else a),str(z['digest'])

def check(enc, facts):
    with np.load(ROOT/'state'/f'{enc}.npz') as z:
        data = {k:z[k] for k in z.files}
    mean = np.mean([source(f'{i:04}',enc)[0][0] for i in range(480,608)], axis=0)
    assert np.allclose(mean,data['mean'],rtol=1.e-10,atol=1.e-10)
    def features(x):
        blocks = []
        weights = [1.] if enc == 'perch' else [.50,.24,.13,.13]
        for j,w in enumerate(weights):
            v = x[:,j] - mean[j]
            blocks.append(np.sqrt(w)*v/np.sqrt((v**2).sum(1,keepdims=True)))
        h = np.hstack(blocks)
        assert np.allclose((h*h).sum(1),1)
        return h
    cross = []
    stats = []
    raw = []
    for j in range(8):
        bank = []
        for i in range(48):
            x,d = source(f'syn{48*j+i:04}',enc)
            assert d.split('/')[-1] == str(i)
            bank.append(features(x))
        bank = np.stack(bank)
        axis = (bank[:32,1]-bank[:32,0]).sum(axis=0)
        axis /= np.linalg.norm(axis)
        assert np.allclose(axis,data['directions'][j],atol=1.e-10)
        held = bank[32:]@axis
        raw.append(held.tolist())
        assert np.allclose(held[:,1]-held[:,0], data['held'][j],atol=1.e-10)
        offdiag = ~np.eye(16,dtype=bool)
        diff = (held[:,1,None]-held[None,:,0])[offdiag]
        cross.append(float(((diff>0) + .5*(diff==0)).mean()))
        stats.append(int((held[:,1]>held[:,0]).sum()))
    assert sum(stats) == json.loads((ROOT/'synthetic.json').read_text())[enc]['synthetic_correct']
    pitch = []
    err = 0.
    for i,q in enumerate(facts):
        a,sig = source(f'{i:04}',enc)
        assert sig == q['digest']
        vec = features(a)
        assert np.allclose(vec[0],data['orig'][i],atol=1.e-7)
        original = vec[0] @ data['directions'].T
        assert np.allclose(original,data['raw_axis'][i],atol=1.e-10)
        # Half squared distance between normalized representations equals cosine distance.
        distance = .5*np.square(vec[[0,2,0,0,0,0,0,0]]-vec[[1,3,4,5,6,7,8,9]]).sum(1)
        err = max(err,float(np.max(abs(distance-data['raw_change'][i]))))
        pitch.append([float(original[0]),float(vec[5]@data['directions'][0])])
    assert err < 1.e-9
    for short,long in [('A','raw_axis'),('B','raw_change')]:
        x = data[long]
        counts = np.sum(x[:480,None,:]>=x[None,480:,:],1)
        deciles = np.clip((10*counts/128).astype(int),0,9)
        assert np.array_equal(deciles,data[short])
    pitch = np.asarray(pitch)[:480]
    results = dict(max_distance_error=err,matched_synthetic_correct=stats,unmatched_synthetic_auc=cross,
                   real_pitch_up=int((pitch[:,1]>pitch[:,0]).sum()), real_pitch_n=len(pitch))
    print(enc,'max error',round(err,14),'unmatched',np.round(cross,3),'real pitch orientation',results['real_pitch_up'],len(pitch),flush=True)
    return results, pitch, raw

def main():
    facts = json.loads((ROOT/'facts.json').read_text())
    outputs = {}
    series = {}
    synthetic = {}
    for name in ['song','perch','mel']:
        outputs[name],series[name],synthetic[name] = check(name,facts)
    table = []
    for i,r in enumerate(facts):
        with np.load(ROOT/'audio'/f'{i:04}.npz') as z:
            y = z['audio']
            assert sha256(y[0].tobytes()).hexdigest()==r['digest']
            assert np.array_equal(y[0,::-1],y[1])
            assert np.all(np.isfinite(y)) and len(y)==10
        if i>=480:
            continue
        if i%32==0:
            assert describe(y[0])==r['direct']
        row = dict(number=i+1,original_hz=r['direct'][1],edited_hz=describe(y[5])[1])
        for enc in series:
            row[enc+'_original'],row[enc+'_edited'] = series[enc][i]
        table.append(row)
    direct = np.array([[r['original_hz'],r['edited_hz']] for r in table])
    ok = direct[:,1]>direct[:,0]
    print('estimated dominant frequency increased',int(ok.sum()),'of',len(ok),'median ratio',np.median(direct[:,1]/direct[:,0]))
    outputs['direct'] = dict(real_pitch_up=int(ok.sum()),real_pitch_n=len(ok),
                             median_ratio=float(np.median(direct[:,1]/direct[:,0])))
    for name,arr in series.items():
        outputs[name]['up_where_direct_agrees'] = int((arr[ok,1]>arr[ok,0]).sum())
        outputs[name]['raw_pitch_corr'] = float(spearmanr(direct[:,0],arr[:,0]).statistic)
        print(name,'up when direct estimate increases',outputs[name]['up_where_direct_agrees'],'of',int(ok.sum()))
    with (ROOT/'pitch_shift.csv').open('w') as f:
        w = csv.DictWriter(f,fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    for name,items in [('embedding_checks',outputs),('synthetic_scores',synthetic)]:
        (ROOT/(name+'.json')).write_text(json.dumps(items, indent=1,allow_nan=False)+'\n')
if __name__=='__main__':
    main()
