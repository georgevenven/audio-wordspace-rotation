"""Frozen readouts: no benchmark answers or focal labels are available to this script."""
from pathlib import Path
import csv,sys,json
from hashlib import sha256
import numpy as np
from scipy.special import softmax
ROOT=Path(__file__).resolve().parent
GAP=ROOT.parent
PRES=GAP.parent/'beans_presence'
sys.path.insert(0,str(GAP))
from compare import original
from perch_score import unit,rollup,mapping
def read(p):return json.loads(p.read_text())
def stream():
    for panel,folder in [('pilot',PRES),('transfer',PRES/'transfer')]:
        rows=read(folder/'manifest.json')
        with np.load(GAP/f'blind_perch_{panel}.npz') as f:
            assert list(f['ids'])==[r['id'] for r in rows]
            yield panel,[r['path'] for r in rows],f,np.load(folder/'vectors.npz')['silent']
    extra=read(ROOT/'extra.json')
    for a in range(0,len(extra),8):
        with np.load(ROOT/'outputs'/f'{a//8:04}.npz') as f:
            assert list(f['paths'])==extra[a:a+8]
            yield 'fresh',extra[a:a+8],f,f['silent']

def combine():
    vocab=list(csv.DictReader((GAP/'perch/groups.csv').open()))
    cls=np.array([r['group'] for r in vocab])
    species=np.array([r['name'] for r in vocab])
    names,idx=np.unique(cls,return_inverse=True)
    matrix=np.eye(len(names))[idx]
    denom=dict(zip(names,matrix.mean(0)))
    data={};features={}
    for panel,paths,f,mute in stream():
        n=len(paths);owner=f['owner']
        prob=rollup(owner,softmax(f['logits'].astype(float),axis=1),n)
        pooled=unit(rollup(owner,f['emb'],n))
        mass=prob@matrix
        win=prob.argmax(1)
        assert np.allclose(mass.sum(1),1)
        for i,(p,digest) in enumerate(zip(paths,f['sha'],strict=True)):
            assert p not in data
            data[p]=dict(panel=panel,silent=bool(mute[i]),digest=str(digest),
                     top_species=str(species[win[i]]),species_class=str(cls[win[i]]),
                     primary_class=str(names[mass[i].argmax()]),
                     **{v:float(mass[i,np.where(names==v)[0][0]]) for v in mapping.values()})
            features[p]=pooled[i]
    assert len(features)==len(data)==3141
    order=sorted(features)
    np.savez(ROOT/'embeddings.npz',paths=order,vectors=np.stack([features[p] for p in order]))
    (ROOT/'file_scores.json').write_text(json.dumps(data,indent=1)+'\n')
    return data,features,denom

def predict(data,features,denom):
    queries=read(ROOT/'manifest.json')
    reference=read(PRES/'manifest.json')
    orig=original('m47')
    clap={r['id']:r['clap'] for r in read(GAP/'predictions.json') if r['panel']=='pilot'}
    items=[]
    for task,taxon in mapping.items():
        ref=[(r,i) for i,r in enumerate(reference) if r['task']==task and not data[r['path']]['silent']]
        q=[r for r in queries if r['task']==task]
        assert len(q)==(2000 if taxon=='Aves' else 1856)
        paths=[r['path'] for r in q]
        prob=np.array([0 if data[p]['silent'] else data[p][taxon] for p in paths])
        # Use the same silent-clip treatment as the original calibration rule.
        threshold=np.median([0 if data[r['path']]['silent'] else data[r['path']][taxon]
                             for r in reference if r['task']==task])
        order=sorted(range(len(q)),key=lambda i:(-prob[i],sha256(q[i]['id'].encode()).hexdigest()))
        positive=set(order[:len(q)//2])
        refmat=np.stack([features[r['path']] for r,_ in ref])
        qmat=np.stack([features[p] for p in paths])
        sim=qmat@refmat.T
        same=np.equal.outer([data[p]['digest'] for p in paths],[data[r['path']]['digest'] for r,_ in ref])
        sim[same]=-np.inf
        nearest=np.argsort(-sim,axis=1)[:,:7]
        assert np.isfinite(np.take_along_axis(sim,nearest,axis=1)).all()
        a=np.array([orig[i] for _,i in ref])[nearest]
        c=np.array([clap[r['id']] for r,_ in ref])[nearest]
        for i,(p,r) in enumerate(zip(paths,q,strict=True)):
            v=data[p];valid=not v['silent']
            items.append(dict(id=r['id'],task=task,path=p,panel=v['panel'],silent=v['silent'],score=float(prob[i]),
                rank=int(i in positive),median_cut=float(threshold),bank=int(prob[i]>threshold),
                top=int(valid and v['species_class']==taxon),mass=int(valid and v['primary_class']==taxon),
                uniform=int(prob[i]>denom[taxon]),astra_knn=int(valid and a[i].sum()>=4),clap_knn=int(valid and c[i].sum()>=4)))
    return items
if __name__=='__main__':
    for l in (ROOT/'fixed.sha256').read_text().splitlines():
        digest,p=l.split('  ',1);assert sha256((ROOT/p).read_bytes()).hexdigest()==digest
    data,emb,denom=combine()
    out=predict(data,emb,denom)
    with (ROOT/'blind.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(out[0]));writer.writeheader();writer.writerows(out)
    print('Ready to score',len(out),'questions from',len(data),'unique files',sum(v['silent'] for v in data.values()),'silent')
