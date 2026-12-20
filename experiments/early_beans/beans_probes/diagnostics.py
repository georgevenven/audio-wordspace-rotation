"""Post-hoc diagnostics on the eight saved replies. No new model inference or training."""
import csv, json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
def read(file):
    return json.loads((ROOT / file).read_text())

info = read('summary.json')
tasks = info['tasks']
methods = [k for k in info['methods'] if k != 'pitch']
with (ROOT / 'scored.csv').open() as f:
    rows = list(csv.DictReader(f))
facts = read('facts.json')[:len(rows)]
assert not any(f['silent'] for f in facts)
assert all(f['path'] == r['path'] for f, r in zip(facts, rows, strict=True))
species, sp = np.unique([r['species'] for r in rows], return_inverse=True)
target = np.array([int(r['gold']) for r in rows])
group = np.array([tasks.index(r['task']) for r in rows])
measurements = np.array([r['direct'] for r in facts], float)
ratings = np.array([[int(r[k+'_rating']) for k in methods] for r in rows])
hits = ((ratings >= 5) == target[:, None]).astype(float)

def interval(a):
    return np.nanpercentile(a, [2.5, 97.5], axis=0).tolist()

def pair_data(cutoff):
    # All distinct positive-negative pairs for the same task, within cutoff semitones.
    hz = measurements[:, 1]
    a,b = np.nonzero((target[:, None] > target[None, :]) & (group[:, None] == group[None, :]))
    keep = 12 * np.abs(np.log2(hz[a]/hz[b])) <= cutoff
    a,b = a[keep],b[keep]
    score = (1 + np.sign(ratings[a]-ratings[b])) / 2
    included = np.unique(np.r_[a,b])
    blocks = []
    per = {}
    for j, t in enumerate(tasks):
        use = group[a] == j
        u,v = a[use],b[use]
        assert len(u) and np.all(sp[u] != sp[v])
        blocks.append((sp[u],sp[v],score[use]))
        per[t] = dict(n_pairs=len(u), n_positive=len(np.unique(u)), n_negative=len(np.unique(v)),
                      auc=dict(zip(methods,score[use].mean(0).tolist())))
    avg = np.mean([s.mean(0) for a,b,s in blocks],axis=0)
    return dict(n_pairs=int(keep.sum()), n_files=len(included), n_species=len(np.unique(sp[included])),
                mean_auc=dict(zip(methods,avg.tolist())), by_task=per),blocks

def boot(blocks):
    # One weight per focal species, shared across tasks and both sides of each comparison.
    r = np.random.default_rng(776411)
    b1,b2 = [],[]
    for _ in range(100):
        w = r.multinomial(len(species), [1/len(species)]*len(species), size=200).astype(float)
        weights = w[:,sp]
        by = []
        for j in range(4):
            z = group==j
            sub = weights[:,z]
            by.append((sub @ hits[z])/sub.sum(1,keepdims=True))
        b1.append(np.mean(by,axis=0))
        by = []
        for u,v,s in blocks:
            weight = w[:,u]*w[:,v]
            den = weight.sum(1,keepdims=True)
            by.append((weight @ s)/np.where(den,den,np.nan))
        b2.append(np.mean(by,axis=0))
    return np.concatenate(b1),np.concatenate(b2)

def comparisons(data,bootdraws):
    result = {}
    for a, b in [('perch_c','perch_d'),('song_c','song_d'),('perch_c','direct'),('song_c','direct'),
                 ('perch_c','song_c'),('perch_c','perch_both'),('song_c','song_both')]:
        i,j = methods.index(a), methods.index(b)
        result[a+'-vs-'+b] = dict(delta=float(data[a]-data[b]), ci=interval(bootdraws[:,i]-bootdraws[:,j]))
    return result

def transfer():
    # The estimated dominant frequency and timing statistics are imperfect external proxies.
    proxies = {
        'register_vs_dominant_hz': (0, measurements[:,1]),
        'tonality_vs_concentration': (1, measurements[:,3]),
        'rise_vs_slope': (3, measurements[:,4]),
        'variation_vs_octave_range': (4, np.log2(measurements[:,2]/measurements[:,0])),
        'pulse_rate_vs_bursts_per_s': (5, measurements[:,6]/[f['duration'] for f in facts]),
        'short_vs_negative_duration': (7, -measurements[:,7])
    }
    result = {}
    for name in ['song','perch','mel']:
        with np.load(ROOT / 'state' / (name+'.npz')) as z:
            v = z['raw_axis'][:480]
            deciles = z['A'].astype(float)
            def corr(x):
                return {k:float(spearmanr(x[:,i], y).statistic) for k,(i,y) in proxies.items()}
            result[name] = dict(raw_spearman=corr(v), decile_spearman=corr(deciles))
    return result

def main():
    plain,_=pair_data(np.inf)
    for k, v in plain['mean_auc'].items():
        assert abs(v-info['methods'][k]['mean_auc'])<1.e-10
    matched,blocks = pair_data(1.)
    bootacc,bootauc=boot(blocks)
    accuracy = dict(zip(methods,hits.mean(0)))
    for i,k in enumerate(methods):
        assert np.allclose(info['methods'][k]['ci'],interval(bootacc[:,i]))
    paired = comparisons(accuracy,bootacc)
    for k, v in paired.items():
        a,b=k.split('-vs-')
        d = hits[:,methods.index(a)]-hits[:,methods.index(b)]
        v.update(gained=int((d>0).sum()),lost=int((d<0).sum()))
        print('accuracy',k, np.round([100*v['delta'],*(100*np.asarray(v['ci']))],2),v['gained'],v['lost'])
    matched.update(intervals={k:interval(bootauc[:,i]) for i,k in enumerate(methods)},
                   valid_draws=int(np.isfinite(bootauc[:,0]).sum()), contrasts=comparisons(matched['mean_auc'],bootauc))
    checks = {str(c):pair_data(c)[0] for c in [.5,2.]}
    corr = transfer()
    print('paired ranking within a semitone',matched['n_pairs'],'pairs',matched['n_files'],'recordings',matched['valid_draws'],'draws')
    for k,v in matched['mean_auc'].items():
        print(k,np.round([v,*matched['intervals'][k]],3), 'by task', np.round([u['auc'][k] for u in matched['by_task'].values()],3))
    for k,v in matched['contrasts'].items():print(k,np.round([v['delta'],*v['ci']],3))
    print('field correlations')
    for name,r in corr.items():print(name,np.round(list(r['decile_spearman'].values()),2))
    out = dict(note='Exploratory cluster bootstrap. Intervals are pointwise. No method refit.',paired_accuracy=paired,
               matched_one_semitone=matched,alternative_calipers=checks,field_proxies=corr)
    (ROOT/'diagnostics.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
if __name__ == '__main__':
    main()
