"""Verify row-to-audio provenance and read the frozen evidence in small batches."""
from species import *
from encode import CACHE,SIG,signal_id,SUBSET,blocks
from functools import lru_cache
from itertools import islice
import sys
from zero.collect_release import digest

GENERAL=CACHE.parent/'general'
FILES=['survey/table.py','survey/collect.py','survey/collect_all_rates.py','survey/encode.py','survey/general.py',
       'survey/registry.py','survey/registry.json','survey/species.py','survey/aliases.json','survey/download.py',
       'docs/transfer-names.md','docs/survey.md','bridge/perch.py','scenes/birdnet.py','sources/bn_labels.txt']
FIELDS=['p_mean','p_max','p_extra','b_mean','b_max','b_local']


def path_for(folder,j):
    return folder/f'part-{j:02d}.npz'


def items(folder):
    return sorted(folder.glob('part-*.npz'),reverse=True)


def read_part(file,fields):
    with np.load(file,allow_pickle=False) as f:
        keys=f['keys'].tolist()
        vals={k:f[k].astype(np.float32) for k in fields}
        assert all(v.shape[0]==len(keys) and np.isfinite(v).all() for v in vals.values())
        assert keys==jread(file.with_suffix('.json'))['keys']
    return keys,vals


def releases(tasks,folder=CACHE,partial=False):
    # Fetch only the relevant rows. An exact duplicate can live in a different release shard.
    if not partial:
        check(A/'features.sha256')
        data=[r for name in tasks for r in jread(A/(name+'.json')).values()]
    else:
        ids=[int(p.stem.split('-')[1]) for p in items(folder)]
        data=[r for j in ids for r in jread(SUBSET/str(j)/'view.json')['rows'] if r['task'] in tasks]
    assert data and len(data)==len({r['key'] for r in data})
    return data


def batches(rows,folder=CACHE,fields=FIELDS,size=64):
    available=defaultdict(list)
    for row in rows:
        available[signal_id(row)].append(row)
    consumed=set()
    for file in items(folder):
        selected=jread(file.with_suffix('.json'))['keys']
        pairs=[(i,k) for i,k in enumerate(selected) if k in available and k not in consumed]
        if not pairs:continue
        keys,features=read_part(file,fields)
        for batch in blocks(pairs,size):
            ids=[i for i,k in batch]
            wanted=[k for i,k in batch]
            assert not consumed.intersection(wanted)
            consumed.update(wanted)
            yield wanted,{k:f[ids] for k,f in features.items()}
    assert consumed==set(available)


def certify():
    check(A/'release.sha256')
    corrected=(A/'collect_all_rates.py').read_bytes()
    old=(A/'collect.py').read_bytes()
    assert old.count(b'1000<=sr<=')==1 and old.replace(b'1000<=sr<=',b'0<sr<=')==corrected
    inputs=[ROOT/n for n in FILES]+[A/'release.sha256']
    pieces=jread(A/'origin.json')['shards']
    assert len(pieces)==31
    general=H(''.join(hashfile(A/p) for p in ('general.py','download.py','encode.py')))
    for folder,fields,signature in [(CACHE,FIELDS+['latent'],SIG),(GENERAL,['logits','latent','repeat'],general)]:
        hashes=[]
        used=set()
        for j in range(30,-1,-1):
            file=path_for(folder,j)
            stamp=file.with_suffix('.json')
            info=jread(stamp)
            assert info['sig']==signature and info['source']==pieces[j]['waveforms']
            assert digest(file)==info['hash' if folder==CACHE else 'digest']
            rows=jread(SUBSET/str(j)/'view.json')['rows']
            if folder==GENERAL:
                rows=[r for r in rows if r['task'] in ('esc50','hiceas','watkins','humbugdb')]
                expected=list(dict.fromkeys(signal_id(r) for r in rows))
            else:
                expected=list(dict.fromkeys(signal_id(r) for r in rows if signal_id(r) not in used))
            keys,vals=read_part(file,fields)
            assert keys==expected
            used.update(keys)
            inputs.append(stamp)
            hashes.append(dict(shard=j,n=len(keys),source=info['source'],digest=info.get('hash',info.get('digest'))))
        print(folder.name,'distinct',len(used),'total',sum(r['n'] for r in hashes))
        name=A/(folder.name+'-features.json')
        save(name,hashes);inputs.append(name)
    freeze(A/'features.sha256',inputs)


if __name__=='__main__':
    certify()
