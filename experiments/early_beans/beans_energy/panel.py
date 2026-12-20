"""Freeze recordings for both studies without reading model responses."""
import csv
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
META = BASE/'beans_crow/cache/metadata.parquet'
PRESENCE = ['amphibian-presence','insect-presence','mammal-presence']
CLASSES = ['Amphibia','Insecta','Mammalia']
SOURCES = ['inaturalist','xeno-canto']
ALIGN = BASE/'beans_alignment'
OLD = BASE/'beans_compete'
SPLIT = BASE/'beans_edit_split'


def rank(tag, value):
    return sha256(('lexicon-q1/'+tag+'/'+str(value)).encode()).hexdigest()


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(path, obj):
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False)+'\n')


def metarows(tasks):
    assert sha256(META.read_bytes()).hexdigest() == '1ae8b0a890b71a0dcc8cb4b96806315aeaa50f5a9c04082ecdf21cfc53c1776f'
    return pq.read_table(META, filters=[('task','in',tasks)]).to_pylist()


def quartets():
    rows = {q['id']:q for q in metarows(['t1-description-mcq'])}
    sample = [r for name in ['manifest.json','paired/manifest.json'] for r in json.loads((ALIGN/name).read_text())]
    assert len(sample) == len({r['path'] for r in sample}) == 288
    assert len({rows[r['id']]['source_file_paths'][0] for r in sample}) == len(sample)
    groups = []
    for src in SOURCES:
        pool = [r for r in sample if r['source'] == src]
        assert len(pool) == 144
        pool.sort(key=lambda q: rank('quartet',q['id']))
        for j in range(0,144,4):
            group = pool[j:j+4]
            assert all(rows[q['id']]['audio_paths'] == [q['path']] and rows[q['id']]['source_datasets'] == [src] for q in group)
            key = rank('case', min(q['id'] for q in group))
            group.sort(key=lambda q:rank('audio',q['id']))
            groups.append(dict(case=key,source=src,files=[dict(id=q['id'],path=q['path']) for q in group]))
    groups.sort(key=lambda r:r['case'])
    return groups


def band_panel():
    prior = json.loads((OLD/'manifest.json').read_text())
    blocked = {r['path'] for r in read_csv(OLD/'source_check.csv')}
    assert len(prior) == 270 and len(blocked) == 878
    rows = read_csv(SPLIT/'transfer_files.csv')
    features = {r['path']:r for r in read_csv(SPLIT/'transfer_blind.csv')}
    fresh = []
    metadata = {}
    for src, quota in zip(SOURCES,[34,26]):
        for taxon in CLASSES:
            pool = [q for q in rows if q['source']==src and q['taxon']==taxon and q['path'] not in blocked]
            # Order within species by hash, take a first example of each before a second, and so on.
            counts = Counter()
            sequence = []
            for row in sorted(pool,key=lambda q:rank('sample',q['path'])):
                sequence.append((counts[row['species']], rank('draw',row['path']),row))
                counts[row['species']] += 1
            selected = [r for _,_,r in sorted(sequence)[:quota]]
            assert len(selected) == quota
            fresh.extend(r['path'] for r in selected)
    assert len(set(fresh)) == 180 and not set(fresh) & blocked
    combined = sorted(prior+fresh,key=lambda p:rank('presentation',p))
    assert len(set(combined)) == len({features[p]['digest'] for p in combined}) == 450
    return [dict(path=p,panel='previous' if p in set(prior) else 'new') for p in combined]


def labels(groups, bands):
    desc = {q['id']:q for q in metarows(['t1-description-mcq'])}
    words = {}
    for group in groups:
        for file in group['files']:
            q = desc[file['id']]
            text, label = [t['content'] for t in q['messages']]
            options = [s.strip().rstrip(',').strip() for s in re.split(r'\b[a-d]\)\s*',text)[1:]]
            assert len(options)==4
            words[file['id']] = options['abcd'.index(label.lower().strip())]
    needed = {r['path'] for r in bands}
    keys = defaultdict(set)
    links = {}
    for q in metarows(['bird-presence', *PRESENCE]):
        p = q['audio_paths'][0]
        if p not in needed:
            continue
        meta = json.loads(q['metadata'])
        assert (q['messages'][1]['content'].strip()=='Yes')==(q['task']==PRESENCE[CLASSES.index(meta['class'])])
        for ids in [q['source_file_paths'],q['source_audio_ids']]:
            assert links.setdefault(ids[0],p) == p
        keys[p].add((meta['class'],meta['species'],q['source_datasets'][0]))
    assert set(keys) == needed and all(len(v)==1 for v in keys.values())
    return words,{p:next(iter(rows)) for p,rows in keys.items()}


def main():
    groups, bands = quartets(), band_panel()
    words, keys = labels(groups,bands)
    print('72 four-way cases',Counter(g['source'] for g in groups))
    repetitions = sum(len({words[r['id']].lower() for r in g['files']})<4 for g in groups)
    print('Within-case duplicate captions',repetitions)
    assert not repetitions
    assert not {r['path'] for r in bands} & {v['path'] for g in groups for v in g['files']}
    for tag in ['previous','new']:
        counts = [keys[r['path']] for r in bands if r['panel']==tag]
        print(tag,Counter((q[0],q[2]) for q in counts),len({s[1] for s in counts}),'species')
    save(ROOT/'panels.json',dict(groups=groups,bands=bands))


if __name__ == '__main__':
    main()
