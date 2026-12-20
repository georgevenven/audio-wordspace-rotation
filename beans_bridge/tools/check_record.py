"""Check the research record without importing models or accessing the network."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def entries(path):
    seen = set()
    for line in path.read_text().splitlines():
        h, rel = line.split('  ', 1)
        if len(h) != 64 or any(x not in 'abcdef0123456789' for x in h):
            raise ValueError(f'Invalid SHA-256 in {path.name}')
        target = (ROOT / rel).resolve()
        if not target.is_relative_to(ROOT) or str(target.relative_to(ROOT)) != rel or rel in seen:
            raise ValueError(f'Invalid manifest path {rel}')
        seen.add(rel)
        yield rel, h


def verify():
    totals = dict(entries(ROOT / 'SHA256SUMS.txt'))
    catalog = json.loads((ROOT / 'record-index.json').read_text())
    for rel, h in totals.items():
        if digest(ROOT / rel) != h:
            raise ValueError(f'Content changed in {rel}')
    refs = {}
    for name in catalog['experiment_manifests']:
        if name not in totals:
            raise ValueError(f'Missing manifest {name}')
        for rel, h in entries(ROOT / name):
            if refs.setdefault(rel, h) != h:
                raise ValueError(f'Conflicting historical digests for {rel}')
    gaps = {item['path']: item['sha256'] for item in catalog['external']}
    if gaps.keys() != refs.keys() - totals.keys():
        raise ValueError('Missing inputs differ from declared exceptions')
    for rel, h in refs.items():
        if totals.get(rel, gaps.get(rel)) != h:
            raise ValueError(f'Broken experiment chain at {rel}')
    print(f"Verified {len(totals):,} archived files and {len(catalog['experiment_manifests']):,} experiment manifests.")
    print(f"Verified contents of {len(refs) - len(gaps):,} referenced files. {len(gaps)} additional digests require external files.")
    for item in catalog['external']:
        print('external', item['path'], item['reason'])
    print('Hashes check internal consistency. They do not prove blind evaluation or model provenance.')


if __name__ == '__main__':
    verify()
