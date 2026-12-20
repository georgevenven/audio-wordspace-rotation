"""Check the pairing, score a log-mel control and audit the locked predictions."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from prepare import REV, compare, pool
from songmae_lab.spectra import wav_to_logmel


def main():
    cache = ROOT / "cache"
    trials = json.loads((ROOT / "trials.json").read_text())
    preds = list(csv.DictReader((ROOT / "predictions.csv").open()))
    z = np.load(ROOT / "blind.npz")
    assert [p["id"] for p in preds] == list(trials) == z["ids"].tolist()
    prompt = (ROOT / "batch.txt").read_bytes()
    assert sha256(prompt).hexdigest() == "d94ad8b94f625d3f84509d1768636027eb0e042d0904b4e90060430b016cccc8"
    numbered = (ROOT / "numbered_prompt.txt").read_bytes()
    assert sha256(numbered).hexdigest() == "7355300656ddb9f03228273d2bcf4192d4b91c76b9fcf65cbc84043829038b9a"
    assert [s for s in numbered.splitlines() if b" | " in s and s[0:2].isdigit()] == prompt.splitlines()
    returned = "".join((ROOT / "sol.txt").read_text().split())
    assert "".join(p["sol6_answer"] for p in preds) == returned
    for name, digest in [
        ("sol62", "831d6f8ae47025998697640a04b437b505cbbba3f23a6e9ec1189838c7d2d637"),
        ("astra63", "fa904b96265c27d2ec87c115ccc01884bebd2dd2ce70df8a4a5a8e39afdde892"),
    ]:
        response = (ROOT / f"{name}.txt").read_bytes()
        assert sha256(response).hexdigest() == digest
        letters = "".join(c for c in response.decode() if c in "ABCD")
        assert "".join(p[name] for p in preds if p["routed_row"]) == letters
    for line, row in zip(prompt.decode().splitlines(), np.flatnonzero(z["route"]), strict=True):
        ordinal, *numbers = line.replace("|", "").split()
        assert int(ordinal) == int(preds[row]["routed_row"])
        assert list(map(int, numbers)) == z["shown"][row].ravel().tolist()

    # Cross-check every answer against the independent description task labels.
    cols = ["task", "metadata", "audio_paths"]
    rows = pq.ParquetFile(cache / "metadata.parquet").read(columns=cols).to_pylist()
    types = {r["audio_paths"][0]: json.loads(r["metadata"])["call_type"]
             for r in rows if r["task"] == "crow-description"}
    for p in preds:
        *refs, q = trials[p["id"]]
        match = [l for l, ref in zip("ABCD", refs) if types[ref] == types[q]]
        assert match == [p["target"]]

    # Same time bins and matching as SongMAE. Remove the per-frame mean
    # across frequency bins so that log-mel cosine compares spectral shape.
    model = Path.home() / ".cache/huggingface/hub/models--georgeven--songmae-base-32x1/snapshots" / REV
    config = SimpleNamespace(**json.loads((model / "config.json").read_text()))
    features = {}
    for name in sorted(types):
        path = cache / Path(name).name
        assert sha256(path.read_bytes()).hexdigest() == path.stem
        y, sr = sf.read(path, dtype="float32")
        assert sr == 16000
        mel = wav_to_logmel(path, config).T
        features[name] = pool(y, mel - mel.mean(axis=1, keepdims=True))
    mel_scores = np.array([[compare(features[q], features[r]) for r in refs]
                           for *refs, q in trials.values()])
    assert np.isfinite(mel_scores).all()
    gold = np.array([p["target"] for p in preds])
    control = np.array(list("ABCD"))[mel_scores.argmax(axis=1)]
    learned = np.array(list("ABCD"))[z["scores"].argmax(axis=1)]
    result = {}
    for j, method in enumerate(["whole", "loud", "local"]):
        assert learned[:, j].tolist() == [p[method] for p in preds]
        a, b = learned[:, j] == gold, control[:, j] == gold
        result[method] = {"songmae": int(a.sum()), "mel": int(b.sum()),
                          "only_songmae": int((a & ~b).sum()), "only_mel": int((b & ~a).sum())}
    print(result)
    (ROOT / "controls.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
