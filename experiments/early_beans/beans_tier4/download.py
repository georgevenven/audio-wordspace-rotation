"""Download and verify the remaining Tier 4 inputs without reading labels."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "beans_crow"))
import fetch as source

TASKS = {
    "otter": "giant-otter-4way",
    "unseen": "unseen-species-4way",
    "zebra": "zebra-4way",
    "gibbon": "gibbon-fewshot-detection-balanced",
    "dcase": "dcase-fewshot-detection-balanced",
}
META = source.CACHE / "metadata.parquet"
CACHE = ROOT / "cache"


def main():
    assert sha256(META.read_bytes()).hexdigest() == source.META
    data = pq.ParquetFile(META).read(columns=["tier", "task", "id", "audio_paths"])
    rows = [r for r in data.to_pylist() if r["tier"] == 4]
    assert {r["task"] for r in rows} == set(TASKS.values()) | {"crow-4way"}
    trials = {}
    for key, name in TASKS.items():
        trial = {r["id"]: r["audio_paths"] for r in rows if r["task"] == name}
        assert len(trial) == (40 if key == "zebra" else 200)
        sizes = {"gibbon": [4, 5], "dcase": [5, 6]}.get(key, [5])
        assert all(len(paths) in sizes for paths in trial.values())
        trials[key] = dict(sorted(trial.items()))
    (ROOT / "trials.json").write_text(json.dumps(trials, indent=1))
    source.CACHE = CACHE
    CACHE.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for name, task in trials.items():
            clips = sorted({p for paths in task.values() for p in paths})
            for i, _ in enumerate(pool.map(source.fetch, clips), 1):
                if i % 100 == 0 or i == len(clips):
                    print(name, i, "of", len(clips), "verified", flush=True)


if __name__ == "__main__":
    main()
