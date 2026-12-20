"""Save minimal metadata to verify file, observation, sound and species overlap offline."""
from hashlib import sha256
from pathlib import Path
import csv
import json
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
RELEASE = BASE / 'beans_crow/cache/metadata.parquet'
TASKS = ['bird-presence','amphibian-presence','insect-presence','mammal-presence']
CLASSES = ['Aves', 'Amphibia', 'Insecta', 'Mammalia']


def read(p):
    return json.loads(p.read_text())


def main():
    checksum = sha256(RELEASE.read_bytes()).hexdigest()
    assert checksum == '1ae8b0a890b71a0dcc8cb4b96806315aeaa50f5a9c04082ecdf21cfc53c1776f'
    old = read(BASE / 'beans_probes/facts.json')
    assert len(old) == 608
    assert [r['path'] for r in old[-128:]] == read(BASE/'beans_probes/reference.json')
    new = read(ROOT/'evidence.json')
    assert len({r['digest'] for r in new + old}) == len({r['path'] for r in new + old}) == 878
    needed = {r['path'] for r in new + old}
    source = {}
    for r in pq.read_table(RELEASE, filters=[('task','in',TASKS)]).to_pylist():
        p = r['audio_paths'][0]
        if p not in needed:
            continue
        meta = json.loads(r['metadata'])
        assert r['source_datasets'] == ['inaturalist']
        assert (r['messages'][1]['content'].strip() == 'Yes') == (meta['class'] == CLASSES[TASKS.index(r['task'])])
        signature = [meta['class'], meta['species'], r['source_audio_ids'][0], r['source_file_paths'][0]]
        item = source.setdefault(p, [*signature[:2], set(), set()])
        assert item[:2] == signature[:2]
        for dest, val in zip(item[2:], signature[2:]):
            dest.add(sha256(val.encode()).hexdigest())
    assert set(source) == needed
    # Only hashes are needed for comparing recording IDs and excerpt content.
    with (ROOT/'source_check.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['panel','path','digest','taxon','species','sound_hashes','observation_hashes'])
        for i, r in enumerate(old + new):
            taxon, sp, sound, obs = source[r['path']]
            split = 'earlier' if i < 480 else ('reference' if i < 608 else 'current')
            writer.writerow([split,r['path'],r['digest'],taxon,sp,' '.join(sorted(sound)),' '.join(sorted(obs))])
    print('Verified 878 metadata records against', checksum)


if __name__ == '__main__':
    main()
