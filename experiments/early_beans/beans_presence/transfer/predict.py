"""Transfer using raw blind responses and frozen vectors. No targets or animal metadata."""
from pathlib import Path
import json,sys
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from batches import TASKS,CODES
WEIGHTS=np.array([.5,.24,.13,.13])

def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-9)

def similarities(references,queries):
    c=references.mean(axis=0,dtype=np.float64)
    ref=unit(references-c)
    test=unit(queries-c)
    return sum(w*(test[:,k]@ref[:,k].T) for k,w in enumerate(WEIGHTS))

def gap(sim,y):
    return sim[:,y==1].mean(axis=1)-sim[:,y==0].mean(axis=1)

def answers(k):
    raw=(ROOT.parent/'responses'/(CODES[k]+'.txt')).read_text().splitlines()
    assert len(raw)==40
    tokens=[]
    for i,line in enumerate(raw):
        label,x,y=line.split()
        assert label==f'{i+1:02d}' and len(x)==len(y)==5 and set(x+y)<=set('01')
        tokens.extend(map(int,x+y))
    return np.array(tokens)

def task_mask(folder,arr,name):
    manifest=json.loads((folder/'manifest.json').read_text())
    assert list(arr['ids'])==[r['id'] for r in manifest]
    mask=np.array([r['task']==name for r in manifest])
    assert mask.sum()==200
    return mask

def infer(task):
    tr=np.load(ROOT.parent/'vectors.npz')
    te=np.load(ROOT/'vectors.npz')
    bank=task_mask(ROOT.parent,tr,task)&~tr['silent']
    q=task_mask(ROOT,te,task)
    assert not set(tr['audio_sha256']) & set(te['audio_sha256'])
    neural=similarities(tr['neural'][bank],te['neural'][q])
    mel=similarities(tr['mel'][bank],te['mel'][q])
    y=answers('neural')[bank]
    top=np.argsort(-neural,axis=1)[:,:7]
    pitch=te['direct'][q,1]
    values=dict(neural=gap(neural,y),swapped=gap(neural,answers('swapped')[bank]),
                mel=gap(mel,y),direct_labels=gap(neural,answers('direct')[bank]),
                combined_labels=gap(neural,answers('combined')[bank]),
                knn=y[top].mean(axis=1)-.5,
                hz_rule=np.where((pitch>=2000)==(task=='bird-presence'),1.,-1.))
    for v in values.values():
        v[te['silent'][q]]=-1
        assert np.isfinite(v).all()
    return dict(ids=te['ids'][q],ref_ids=tr['ids'][bank],similarity=neural,votes=y,**values)

if __name__=='__main__':
    for task in TASKS:
        out=infer(task)
        np.savez(ROOT/f'{task}.npz',**out)
        print(task,len(out['ref_ids']),'reference items and',len(out['ids']),'queries')
