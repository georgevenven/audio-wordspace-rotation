"""Cache only the BEANS-Next crow matching inputs at the paper revision."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import pyarrow.parquet as pq
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
REV = "bef51eaa9cba023266505ccbd276f87e19c7fef1"
URL = f"https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Next/resolve/{REV}/test/"
META = "1ae8b0a890b71a0dcc8cb4b96806315aeaa50f5a9c04082ecdf21cfc53c1776f"


def fetch(name):
    path = CACHE / Path(name).name
    digest = META if name == "metadata.parquet" else path.stem
    if path.exists() and sha256(path.read_bytes()).hexdigest() == digest:
        return
    retry = Retry(total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    with requests.Session() as client:
        client.mount("https://", HTTPAdapter(max_retries=retry))
        response = client.get(URL + name, timeout=40)
        response.raise_for_status()
    assert sha256(response.content).hexdigest() == digest, name
    path.write_bytes(response.content)


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    fetch("metadata.parquet")
    table = pq.ParquetFile(CACHE / "metadata.parquet").read(columns=["task", "id", "audio_paths"])
    trials = {r["id"]: r["audio_paths"] for r in table.to_pylist() if r["task"] == "crow-4way"}
    clips = sorted({path for row in trials.values() for path in row})
    assert len(clips) == len(trials) == len({row[-1] for row in trials.values()}) == 200
    assert all(len(row) == len(set(row)) == 5 for row in trials.values())
    (ROOT / "trials.json").write_text(json.dumps(trials, indent=1, sort_keys=True))
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, _ in enumerate(pool.map(fetch, clips), 1):
            if i % 50 == 0:
                print(i, "unique crow WAVs verified", flush=True)
