"""Validate experiment inputs and dependency chains without starting any model."""
from common import *
import csv,sys
from collections import defaultdict
def list_manifests():
    return sorted(f for folder in ROOT.iterdir() if folder.is_dir() and folder.name not in {
                    'tools','cache','models','sources','.git','exhibit','release','__pycache__'}
                    for f in folder.rglob('*.sha256'))
def validate():
    hashes={};locks=list_manifests()
    for lock in locks:
        for line in lock.read_text().splitlines():
            expected,rel=line.split('  ',1)
            source=ROOT/rel
            assert source.resolve().is_relative_to(ROOT.resolve()),(rel,'outside study')
            if source not in hashes:hashes[source]=hashfile(source)
            assert expected==hashes[source],(str(lock.relative_to(ROOT)),rel,'changed')
    print('valid evidence manifests',len(locks),'unique source files',len(hashes))
    return len(locks),len(hashes)
def summary():
    files=defaultdict(list)
    for lock in list_manifests():
        p=lock.parent
        if lock.name!='inputs.sha256' or not (p/'jobs.json').is_file():continue
        jobs=jread(p/'jobs.json')
        if not jobs or 'prompt' not in next(iter(jobs.values())) or 'images' in next(iter(jobs.values())):continue
        result=p/'answers.jsonl'
        n=sum(1 for line in result.open() if line.endswith('\n')) if result.exists() else 0
        assert n<=len(jobs),(p,n,len(jobs))
        finished=(p/'answers.sha256').exists()
        if finished:assert n==len(jobs)
        files[p.relative_to(ROOT).parts[0]].append((n,len(jobs),int(finished)))
    for name,steps in files.items():
        done,total,locked=map(sum,zip(*steps))
        print(f'{name:14s} {done:6d} of {total:6d} model outputs, {locked} of {len(steps)} sets locked')
    print('These counts omit native-vector and image experiments, which have separate manifests.')
if __name__=='__main__':
    validate()
    summary()

