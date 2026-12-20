"""Shared, label-free input handling for the two additional detection tasks."""
from common import *
import sys
import numpy as np
sys.path.insert(0,str(ROOT/'overlap'))
from corpus import SETS,batches,Z,J,SUBSET
FIELD=ROOT/'field'
VENDOR=ROOT/'cache/zero/scorer/beans_zero'
CONFIG=VENDOR/'beans_zero_dataset_config.json'
assert hashfile(CONFIG)=='cd2b35bbb737f50655f6f054c4eda4a5733cb81d86965e0a15e46b413fc71660'
SETTINGS={x['name']:x for x in jread(CONFIG)['metadata']['components']}
LABELS={g:SETTINGS[s[0]]['labels'] for g,s in SETS.items()}
assert [len(LABELS[k]) for k in ['gibbon','dcase']]==[4,18]
assert LABELS['gibbon'][-1]=='None'


def fileset(name):
    check(Z/'release.sha256')
    items=jread(Z/(SETS[name][0]+'.json'))
    prompts={r['prompt'] for r in items.values()}
    assert len(prompts)==1
    question=next(iter(prompts))
    assert all(label in question for label in LABELS[name])
    return items


def partial(name,n=64):
    ids,x=next(batches(name,1))
    return ids[:n],x[:n]


def commit(name,paths):
    files=[Path(__file__),ROOT/'overlap/corpus.py',ROOT/'docs/field.md',Z/'release.sha256',*paths]
    freeze(FIELD/(name+'.sha256'),files)


def save_batch(folder,name,data):
    path=folder/(name+'.json')
    if path.exists():assert jread(path)==data
    else:save(path,data,True)


def cache_dir(name,files):
    signature=H('\n'.join(hashfile(f) for f in files))
    directory=ROOT/'cache/field'/name/signature[:16]
    directory.mkdir(exist_ok=True,parents=True)
    return directory


def finish(folder,expected):
    data={}
    for f in sorted(folder.glob('*.json')):
        part=jread(f)
        assert not data.keys() & part.keys()
        data.update(part)
    assert data.keys()==expected.keys()
    return {k:data[k] for k in expected}
