"""Freeze the recording selection, then extract the shared input for each arm."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np
from songmae_lab import presets
from songmae_lab.annotations import load_annotations, recording_stem, select_fit_windows
from songmae_lab.spectra import load_spec

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEMO = {"bf": "4_bird10", "zf": presets.SPECIES["zf"].demo, "canary": presets.SPECIES["canary"].demo}
PREFIX = {"bf": "B", "zf": "Z", "canary": "C"}
VERSION = "astra-unseen-20261218-v1"
SNAPSHOT = "d47970abb03ad01c575bd98ed21932283d00eaa0"
def digest(s):
    return sha256(s.encode()).hexdigest()

def save(path, data):
    text = json.dumps(data, indent=2, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != text:
        raise RuntimeError(f"Refusing to replace locked file {path}")
    path.write_text(text)

def previous_code_fit(groups, key):
    """Recreate the earlier multi.py codebook sampling to exclude those sources too."""
    pool = []
    for bird, stems in sorted(groups.items()):
        if key == "bf" and bird == "bird10":
            continue
        if key == "zf" and bird not in {"S389","B402","Y389","G413","B447","R425"}:
            continue
        taken = set(np.linspace(0, len(stems)-1, 32 if key=="canary" else 16).round().astype(int))
        pool.extend(s for i,s in enumerate(sorted(stems)) if i not in taken)
    return {pool[i] for i in np.random.default_rng(0).permutation(len(pool))[:20]}

def select():
    selection = {}
    for key in ["canary","bf","zf"]:
        cfg = presets.SPECIES[key]
        specs = presets.DEFAULT_SPEC_ROOT / cfg.spec_dir
        ann = load_annotations(presets.DEFAULT_ANNOTATIONS_DIR / cfg.annotations)
        fit = [{"name":p.stem, "start":int(start)}
               for p,start,_ in select_fit_windows(ann, specs, DEMO[key], n_windows=20, seed=0)]
        assert len(fit)==20
        seen = {p.parent.name for p in (ROOT/"multi"/key).glob("*/*/spans.json")}
        seen.update(p.name.split("__")[-1] for p in (ROOT/"seg_llm").glob(key+"__*"))
        groups = defaultdict(list)
        eligible = set()
        for r in ann["recordings"]:
            name = recording_stem(r)
            path = specs / (name+".npy")
            events = r.get("detected_events")
            if not events or not path.exists() or np.load(path,mmap_mode="r").shape[0] < 1000:
                continue
            groups[r["recording"]["bird_id"]].append(name)
            # Keep the first five seconds of the recording, with at least one song
            # event intersecting them. No syllable labels, counts or unit times.
            if any(e["onset_ms"] < 5000 and e["offset_ms"] > 0 for e in events):
                eligible.add(name)
        prior_fit = previous_code_fit(groups,key)
        blocked = {DEMO[key], *(r["name"] for r in fit), *prior_fit, *seen}
        eligible -= blocked
        # The old BF vocabulary experiment used bird10. Avoid all of it.
        # For zebra finches use birds outside the earlier study and the demo.
        old_birds = {p.name for p in (ROOT/"multi"/key).iterdir() if p.is_dir()}
        birds = [b for b in groups if b!="bird10" and (key!="zf" or b not in old_birds | {"O144"})]
        salt = VERSION+key
        if key == "canary":
            birds = ["llb3_annot","llb16_annot","llb11_annot"]
        else:
            birds = sorted(birds,key=lambda b:digest(salt+b))[:4]
        ordered = {bird:sorted(eligible.intersection(groups[bird]),key=lambda x:digest(salt+x)) for bird in birds}
        rows = []
        for i in range(4):
            bird = birds[i%len(birds)]
            name = ordered[bird][i//len(birds)]
            assert name not in blocked
            rows.append(dict(id=PREFIX[key]+str(i+1),bird=bird,name=name,start=0,eligible_in_bird=len(ordered[bird])))
        print(key, "prior windows",len(seen),"selected", [r["name"] for r in rows], flush=True)
        selection[key] = dict(held_out=rows, fit=fit, previous_windows=sorted(seen),previous_fit=sorted(prior_fit))
    save(HERE/"selection.json",selection)

def extract():
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from songmae_lab.model import SongMAEBackend
    from songmae_lab.ssm import similarity_matrix
    from songmae_lab.prep import smooth_mode,code_spans,build_span_payload
    import torch
    torch.manual_seed(0)
    model_path = Path.home()/".cache/huggingface/hub/models--georgeven--songmae-base-32x1/snapshots"/SNAPSHOT
    backend = SongMAEBackend(model_source=str(model_path),layers=(5,))
    print("SongMAE",backend.device,SNAPSHOT,flush=True)
    selection = json.loads((HERE/"selection.json").read_text())
    cache = HERE/"cache"
    cache.mkdir(exist_ok=True)
    for key,group in selection.items():
        cfg = presets.SPECIES[key]
        def encode(item):
            x = load_spec(presets.DEFAULT_SPEC_ROOT / cfg.spec_dir / (item["name"]+".npy"))
            x = x[:,item["start"]:item["start"]+1000]
            assert x.shape == (128,1000) and np.isfinite(x).all()
            return x,backend.embed_spectrogram(x,layers=(5,))[0]
        fit = np.concatenate([encode(item)[1] for item in group["fit"]])
        pca = PCA(64,whiten=True,random_state=0).fit(fit)
        book = KMeans(16, n_init=5,random_state=0).fit(pca.transform(fit))
        for item in group["held_out"]:
            spec,feat = encode(item)
            codes = book.predict(pca.transform(feat))
            spans = code_spans(smooth_mode(codes,16,half_width=5),16,min_frames=6)
            payload = build_span_payload(spec,spans,similarity_matrix(feat),16,cfg.name.lower(),1000)
            save(cache/(item["id"]+".json"),payload)
            np.save(cache/(item["id"]+".npy"),spec)
            print(item["id"],len(spans),"spans",flush=True)

if __name__ == "__main__":
    if sys.argv[1]=="select": select()
    elif sys.argv[1]=="extract": extract()
    else: raise SystemExit("Run prepare.py select, then prepare.py extract")
