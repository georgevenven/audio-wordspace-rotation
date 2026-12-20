"""Fixed taxonomic mass readout and logit-free transfer. No fitting or label-tuned thresholds."""
from pathlib import Path
from collections import Counter
import csv,json,sys
import numpy as np
from scipy.special import softmax
from scipy.stats import rankdata

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from compare import BASE,TASKS,original
mapping={'bird-presence':'Aves','amphibian-presence':'Amphibia'}
def rollup(own,arr,n):
    out=np.zeros((n,arr.shape[-1]),float)
    np.add.at(out,own,arr)
    return out/np.bincount(own)[:,None]
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-9)

def predict(panel):
    m=np.load(ROOT/f'blind_perch_{panel}.npz')
    with (ROOT/'perch/groups.csv').open() as f:keys=list(csv.DictReader(f))
    labels=np.array([r['name'] for r in keys])
    groups=np.array([r['group'] for r in keys])
    names,idx=np.unique(groups,return_inverse=True)
    n=len(m['ids'])
    folder=BASE if panel=='pilot' else BASE/'transfer'
    rec=json.loads((folder/'manifest.json').read_text())
    a=np.load(folder/'vectors.npz')
    assert np.array_equal(m['ids'],a['ids']) and list(m['ids'])==[v['id'] for v in rec]
    # A single 52 ms clip was padded in the earlier SongMAE transfer study.
    diff=np.flatnonzero(m['sha']!=a['audio_sha256'])
    assert list(diff)==([126] if panel=='transfer' else [])
    probs=rollup(m['owner'],softmax(m['logits'].astype(float),axis=-1),n)
    masses=probs@np.eye(len(names))[idx]
    assert np.allclose(masses.sum(1),1)
    top=probs.argmax(1)
    out=[]
    for i,r in enumerate(rec):
        task=r['task'];cat=mapping[task]
        c=list(names).index(cat)
        silent=bool(a['silent'][i])
        out.append(dict(id=r['id'],task=task,panel=panel,head=int(names[masses[i].argmax()]==cat and not silent),
              top_species_class=int(groups[top[i]]==cat and not silent),top_species=str(labels[top[i]]),
              target_mass=float(masses[i,c]) if not silent else 0.0,top_group=str(names[masses[i].argmax()]) if not silent else 'silence'))
    return out

def embed(panel):
    m=np.load(ROOT/f'blind_perch_{panel}.npz')
    return unit(rollup(m['owner'],m['emb'],len(m['ids'])))

def knn(one,two):
    # No species outputs, true labels or predicted class names enter this calculation.
    ref=embed('pilot'); test=embed('transfer')
    votes=original('m47')
    silent=np.load(BASE/'vectors.npz')['silent']
    for t in TASKS:
        ids=[i for i,r in enumerate(one) if r['task']==t and not silent[i]]
        q=[i for i,r in enumerate(two) if r['task']==t]
        top=np.argsort(-(test[q]@ref[ids].T),axis=1)[:,:7]
        for j,a in zip(q,top):
            two[j]['knn_astra']=int(votes[ids][a].sum()>=4)
            two[j]['closest']=one[ids[a[0]]]['id']

def score(panel,rows):
    folder=BASE if panel=='pilot' else BASE/'transfer'
    meta={r['id']:r for r in csv.DictReader((folder/'predictions.csv').open())}
    bank={r['id']:r for r in csv.DictReader((BASE/'predictions.csv').open())}
    out={}
    for t in TASKS:
        selected=[r for r in rows if r['task']==t]
        y=np.array([int(meta[r['id']]['gold']) for r in selected])
        stats={}
        for k in ['head','top_species_class']+(['knn_astra'] if panel=='transfer' else []):
            v=np.array([r[k] for r in selected])
            stats[k]=dict(hits=int((v==y).sum()),tp=int((v*y).sum()),tn=int(((1-v)*(1-y)).sum()))
        if panel=='transfer':
            stats['neighbor_concordance']=int(sum(bank[r['closest']]['gold']==meta[r['id']]['gold'] for r in selected))
        stats['auc']=float((rankdata([r['target_mass'] for r in selected])[y==1].sum()-5050)/10000)
        stats['top_species_exact']=int(sum(r['top_species']==meta[r['id']]['species'] for r in selected))
        stats['by_source']={s:dict(n=sum(meta[r['id']].get('source','inaturalist')==s for r in selected),
           hits=sum(r['head']==int(meta[r['id']]['gold']) for r in selected if meta[r['id']].get('source','inaturalist')==s)) for s in ['inaturalist','xeno-canto']}
        print(panel,t,stats)
        out[t]=stats
    return out
if __name__=='__main__':
    one=predict('pilot')
    if '--pilot' in sys.argv:
        score('pilot',one)
    else:
        two=predict('transfer')
        knn(one,two)
        (ROOT/'perch_predictions.json').write_text(json.dumps(one+two,indent=1)+'\n')
        result=dict(pilot=score('pilot',one),transfer=score('transfer',two))
        (ROOT/'perch_scores.json').write_text(json.dumps(result,indent=1)+'\n')
