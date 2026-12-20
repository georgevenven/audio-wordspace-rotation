"""Read only published target vocabularies, encoder output names, and a local independent taxonomy."""
from common import *
from collect import SETTINGS,A,CONFIG
from pathlib import Path
import numpy as np
import sqlite3,zlib,csv,re,unicodedata

PERCH=BASE/'beans_gap/perch'
DB=PERCH/'taxonomy_database.sqlite'
FLORA=PERCH/'labels.csv'
BIRDS=ROOT/'sources/bn_labels.txt'
LEVELS=('species','genus','family')
REGISTRY=('common','genus','family','order','classes')


def vocabulary(task):
    return SETTINGS[task]['labels']


def normalize(name):
    name=unicodedata.normalize('NFKD',name)
    return re.sub(r'[^a-z0-9]','',name.lower())


def ids(blob):
    raw=zlib.decompress(blob)
    assert raw[0] in (1,2)
    return np.frombuffer(raw[1:],dtype='<u2' if raw[0]==1 else '<u4')


def read_labels():
    with FLORA.open() as f:perch=[k[0] for k in list(csv.reader(f))[1:]]
    birdnet=[x.split('_',1) for x in BIRDS.read_text().splitlines()]
    assert len(perch)==14795 and len(birdnet)==6522
    return perch,birdnet


def registry():
    perch,birdnet=read_labels()
    search=set(perch).union(v[0] for v in birdnet)
    for level in LEVELS:search.update(vocabulary('unseen-'+level+'-sci'))
    conn=sqlite3.connect('file:'+str(DB)+'?immutable=1&mode=ro',uri=True)
    keys={uid:name for uid,name in conn.execute('select uid,value from strings') if name in search}
    out={k:{} for k in sorted(search)}
    # The older taxonomy fills synonyms retained by the encoders. Prefer the more recent mapping.
    crosswalk={}
    for edition in ['inat2024','inat2026_species']:
        for field in REGISTRY:
            tag=edition+'_to_'+field
            pair=conn.execute('select source_uids,target_uids from mappings where name=?',(tag,)).fetchone()
            if pair is None:continue
            src,dst=map(ids,pair)
            assert len(src)==len(dst)
            keep=np.isin(src,np.array(list(keys),dtype='i8'))
            crosswalk[field,edition]=dict(zip(src[keep].tolist(),dst[keep].tolist(),strict=True))
    wanted=set().union(*(v.values() for v in crosswalk.values()))
    names={uid:name for uid,name in conn.execute('select uid,value from strings') if uid in wanted}
    for (field,_),mapping in crosswalk.items():
        for src,dst in mapping.items():out[keys[src]][field]=names[dst]
    conn.close()
    for k,row in out.items():
        if ' ' in k:row.setdefault('genus',k.split()[0])
    bn=dict(birdnet)
    for k,v in out.items():
        if k in bn:v['bn_common']=bn[k]
    return dict(perch=perch,birdnet=[x[0] for x in birdnet],registry=out)


def verify(v):
    rows=v['registry']
    print('Registry values',len(rows),Counter(c for k in v['perch'] for c in rows[k]))
    available=set(v['perch']+v['birdnet'])
    common={normalize(r[field]):name for name,r in rows.items() for field in ('bn_common','common') if field in r and name in available}
    for target in ['cbi','enabirds','rfcx','watkins','humbugdb']:
        missing=[k for k in vocabulary(target) if normalize(k) not in common]
        print(target,len(vocabulary(target))-len(missing),'of',len(vocabulary(target)),'unmapped',missing[:40])
    for level in LEVELS:
        key='unseen-'+level+'-'
        names=vocabulary(key+'sci')
        tax=vocabulary(key+'tax')
        aliases=vocabulary(key+'cmn')
        pairs=[(i,k,aliases[i],rows[k].get('common','')) for i,k in enumerate(names)
            if normalize(rows[k].get('common',''))!=normalize(aliases[i])]
        suffix=[(a,b) for a,b in zip(names,tax) if not b.endswith(a)]
        counts=Counter(('both' if k in v['birdnet'] else 'perch') if k in v['perch'] else
            'birdnet' if k in v['birdnet'] else 'missing' for k in names)
        print(level,counts,'bad tax suffix',len(suffix),suffix[:2],'common disagreement',len(pairs),pairs[:6])


def main():
    result=registry()
    reg=A/'registry.json'
    if reg.is_file():
        assert jread(reg)==result
    else:save(reg,result,True)
    verify(result)


if __name__=='__main__':main()
