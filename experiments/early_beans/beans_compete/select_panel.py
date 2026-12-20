"""Balanced selection by source, previous use and species. Never read any predictions."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import csv
import json
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
TASKS=['bird-presence','amphibian-presence','insect-presence','mammal-presence']
CLASSES=['Amphibia','Insecta','Mammalia']
RELEASE=BASE/'beans_crow/cache/metadata.parquet'

def hash_order(salt,path):
    return sha256(('three-taxa-v1/'+salt+'/'+path).encode()).hexdigest()

def avoid_paths():
    prior=set(json.loads((BASE/'beans_groups/measurements.json').read_text()))
    for folder in ['beans_presence','beans_presence/transfer','beans_alignment','beans_crow','beans_tier4']:
        prior.update('audio/'+p.stem[:2]+'/'+p.name for p in (BASE/folder/'cache').glob('*.wav'))
    return prior

def metadata():
    assert sha256(RELEASE.read_bytes()).hexdigest()=='1ae8b0a890b71a0dcc8cb4b96806315aeaa50f5a9c04082ecdf21cfc53c1776f'
    records=pq.read_table(RELEASE,filters=[('task','in',TASKS)]).to_pylist()
    old={r['path'] for r in json.loads((BASE/'beans_probes/facts.json').read_text())}
    assert len(old)==608
    species={json.loads(q['metadata'])['species'] for q in records if q['audio_paths'][0] in old}
    prior=avoid_paths()
    known={}
    for q in records:
        p=q['audio_paths'][0]
        meta=json.loads(q['metadata'])
        key=(meta['species'],meta['class'],q['source_datasets'][0])
        known.setdefault(p,set()).add(key)
    rows=[]
    with (BASE/'beans_edit_split/transfer_files.csv').open() as f:
        for q in csv.DictReader(f):
            p=q['path']
            if q['taxon'] not in CLASSES or q['source']!='inaturalist' or len(known[p])!=1:
                continue
            assert p not in old and (q['species'],q['taxon'],q['source']) in known[p]
            new=int(q['species'] not in species)
            assert new==int(q['unseen_species'])
            rows.append(dict(path=p,taxon=q['taxon'],species=q['species'],source=q['source'],
                             absent_from_608=new,in_earlier_panels=int(p in prior)))
    return rows

def choose(pool,n_old,n_fresh):
    # Integer selection. Maximize species count first, then resolve ties by fixed hashes.
    rows=sorted(pool,key=lambda q:hash_order('pick',q['path']))
    allsp=sorted({q['species'] for q in rows})
    n=len(rows)
    m=len(allsp)
    incidence=np.array([[int(q['species']==sp) for q in rows] for sp in allsp])
    target=np.array([int(q['in_earlier_panels']) for q in rows])
    quotas=np.array([n_old,n_fresh])
    eq=np.hstack([np.vstack([target,1-target]),np.zeros((2,m))])
    c=np.r_[np.arange(n)/max(n,1),np.full(m,-(n+1.))]
    constraints=[LinearConstraint(eq,quotas,quotas),
                 LinearConstraint(np.hstack([incidence,-np.eye(m)]),0,np.inf),
                 LinearConstraint(np.hstack([incidence,np.zeros((m,m))]),0,4)]
    sol=milp(c,integrality=1,bounds=Bounds(0,1),constraints=constraints)
    if not sol.success:
        raise RuntimeError((rows[0],quotas,sol.message))
    out=[r for r,x in zip(rows,sol.x[:n]) if x>.5]
    assert len(out)==n_old+n_fresh and sum(r['in_earlier_panels'] for r in out)==n_old
    return out

def select():
    pool=metadata()
    panel=[]
    info=[]
    for taxon in CLASSES:
        for new,n_old,n_fresh in [(1,33,17),(0,13,27)]:
            cell=[r for r in pool if r['taxon']==taxon and r['absent_from_608']==new]
            picked=choose(cell,n_old,n_fresh)
            panel.extend(picked)
            c=Counter(r['species'] for r in picked)
            info.append(dict(taxon=taxon,absent_from_608=new,eligible=len(cell),n=len(picked),earlier=n_old,
                             species=len(c),max_files=max(c.values())))
    panel.sort(key=lambda r:hash_order('order',r['path']))
    assert len(panel)==len({r['path'] for r in panel})==270 and max(Counter(r['species'] for r in panel).values())<=4
    return panel,info

if __name__=='__main__':
    panel,info=select()
    for r in info:
        print(r)
    (ROOT/'manifest.json').write_text(json.dumps([r['path'] for r in panel],indent=1)+'\n')
    (ROOT/'strata.json').write_text(json.dumps(info,indent=1)+'\n')
