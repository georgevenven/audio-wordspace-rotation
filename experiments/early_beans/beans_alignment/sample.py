"""Freeze a source-balanced pilot and retrieve only the pinned audio by content hash."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
import pyarrow.parquet as pq
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'beans_crow'))
from fetch import META, URL

META_PATH = ROOT.parent / "beans_crow/cache/metadata.parquet"
TASK = "t1-description-mcq"
SEED = "songmae_semantics_v1"
def rank(name):
    return sha256((SEED + name).encode()).hexdigest()

def rows():
    assert sha256(META_PATH.read_bytes()).hexdigest() == META
    return pq.read_table(META_PATH, filters=[('task', '=', TASK)]).to_pylist()

def sample():
    manifest = []
    used = set()
    pool = rows()
    for source in ['inaturalist', 'xeno-canto']:
        keep = []
        for row in sorted(pool, key=lambda r:rank(r['id'])):
            path, = row["audio_paths"]
            if row['source_datasets'] != [source] or path in used:
                continue
            used.add(path)
            keep.append(dict(id=row['id'], path=path, source=source,
                             options=row["messages"][0]["content"].split("Options: ")[-1].strip()))
        assert len(keep) >= 48
        manifest += keep[:48]
    return sorted(manifest, key=lambda r: rank("order"+r["id"]))

def fetch(record):
    path = ROOT / 'cache' / Path(record['path']).name
    if path.exists() and sha256(path.read_bytes()).hexdigest() == path.stem:
        return path.stat().st_size
    with requests.Session() as client:
        retry = Retry(total=3, backoff_factor=1, status_forcelist=[429,500,502,503,504])
        client.mount('https://', HTTPAdapter(max_retries=retry))
        response = client.get(URL + record['path'], timeout=35)
        response.raise_for_status()
    assert sha256(response.content).hexdigest() == path.stem
    path.write_bytes(response.content)
    return len(response.content)

if __name__ == '__main__':
    records = sample()
    (ROOT/'manifest.json').write_text(json.dumps(records,indent=1)+'\n')
    print(len(records), 'unique clips chosen',flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, size in enumerate(pool.map(fetch,records),1):
            if i%12==0 or i==1:
                print(i, size, flush=True)
