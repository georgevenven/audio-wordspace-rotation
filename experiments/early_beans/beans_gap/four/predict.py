"""First principles recomputation. Verify all audio, the vocabulary and the earlier two tasks."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import csv,sys,json
import numpy as np
ROOT=Path(__file__).resolve().parent
GAP=ROOT.parent
FULL=GAP/'full'
PRES=GAP.parent/'beans_presence'
sys.path.insert(0,str(FULL))
from readout import stream
TAXA={'bird-presence':('Aves',1367553),'amphibian-presence':('Amphibia',55051),
      'insect-presence':('Insecta',63366),'mammal-presence':('Mammalia',15389)}
BASE=1542778
def read(p):return json.loads(p.read_text())
def batches():
    yield from stream()
    xs=read(ROOT/'extra.json')
    for i in range(0,len(xs),8):
        with np.load(ROOT/'outputs'/f'{i//8:04}.npz') as f:
            assert list(f['paths'])==xs[i:i+8]
            yield 'additional',xs[i:i+8],f,f['silent']

def verify(name):
    panel,path=name
    folder={'pilot':PRES,'transfer':PRES/'transfer','fresh':FULL,'additional':ROOT}[panel]
    p=folder/'cache'/Path(path).name
    assert sha256(p.read_bytes()).hexdigest()==p.stem
    return p.stat().st_size

def check():
    rows=read(ROOT/'manifest.json')
    original=list(csv.DictReader((FULL/'blind.csv').open()))
    match={r['id']:r for r in original}
    prior=read(FULL/'file_scores.json')
    groups=list(csv.DictReader((GAP/'perch/groups.csv').open()))
    labels=(GAP/'perch/labels.csv').read_text().splitlines()[1:]
    assert [r['name'] for r in groups]==labels and len(labels)==14795
    taxon=np.array([r['group'] for r in groups])
    indices={cls:np.flatnonzero(taxon==cls) for cls,_ in TAXA.values()}
    all_data={};hashes={};file_list=[];n_windows=0
    for panel,paths,f,mute in batches():
        raw=f['logits'].astype('float64')
        assert np.isfinite(raw).all()
        a=np.exp(raw-raw.max(axis=1,keepdims=True))
        a/=a.sum(axis=1,keepdims=True)
        owner=f['owner']
        assert np.all(np.diff(owner)>=0) and set(owner)==set(range(len(paths)))
        assert np.bincount(owner).max()<=2
        n_windows+=len(a)
        for i,(path,digest) in enumerate(zip(paths,f['sha'],strict=True)):
            assert path not in all_data
            p=a[owner==i].mean(axis=0)
            top=int(p.argmax())
            assert abs(p.sum()-1)<1e-12
            rec=dict(panel=panel,silent=bool(mute[i]),top=str(taxon[top]))
            for cls,idx in indices.items():rec[cls]=0. if mute[i] else float(p[idx].sum())
            all_data[path]=rec
            hashes[path]=str(digest)
            file_list.append((panel,path))
            if path in prior:
                old=prior[path]
                assert old['digest']==digest and old['silent']==bool(mute[i])
                assert old['top_species']==labels[top] and old['species_class']==rec['top']
                if not mute[i]:
                    for cls in ['Aves','Amphibia']:assert abs(rec[cls]-old[cls])<1e-12
    assert set(all_data)=={r['path'] for r in rows} and len(all_data)==3733
    with ThreadPoolExecutor(max_workers=4) as pool:size=sum(pool.map(verify,file_list))
    out=[]
    audit=dict(files=len(all_data),rows=len(rows),waveforms=len(set(hashes.values())),bytes=size,windows=n_windows,matched_two_tasks=len(original),boundary={})
    for t,(group,n) in TAXA.items():
        q=[r for r in rows if r['task']==t]
        cutoff=n/BASE
        scores=[all_data[r['path']][group] for r in q]
        upper=np.sort(scores)[len(q)//2]
        lower=np.sort(scores)[len(q)//2-1]
        assert upper>lower
        audit['boundary'][t]=dict(low=lower,high=upper,cutoff=cutoff)
        for r,s in zip(q,scores,strict=True):
            rec=all_data[r['path']]
            v=dict(**r,panel=rec['panel'],score=s,cutoff=cutoff,
                   prior=int(s>cutoff),rank=int(s>=upper),top=int(rec['top']==group and not rec['silent']))
            if r['id'] in match:
                old=match[r['id']]
                assert r['path']==old['path'] and abs(float(old['score'])-s)<1e-12
                for k in ['rank','top']:assert int(old[k])==v[k]
                assert int(old['bank'])==int(s>float(old['median_cut']))
            out.append(v)
    assert len(out)==4940 and len({r['id'] for r in out})==4940
    with (ROOT/'blind.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    (ROOT/'audit.json').write_text(json.dumps(audit,indent=1)+'\n')
    print('Reproduced the earlier two tasks.',audit)
if __name__=='__main__':check()
