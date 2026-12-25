"""Feature banks for v5, built ONLY from clips that never entered the v3/v4 banks. No LLM is used here.
  fsd50k   : same 100 classes; single-label dev clips left out of the v3/v4 bank + single-label eval clips
             (classes with >= 5 such clips; at most 24 per class). Dasheng, identical preprocessing.
  birdsong : Bengalese finch recordings whose stem is absent from multi/bf (the v3/v4 corpus). SongMAE layer 6.
  images   : CIFAR-100 TRAIN images (v3 used only the test split). DINOv2-base CLS.
"""
import concurrent.futures, csv, glob, json, os, shutil, sys, urllib.request
from collections import defaultdict
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
BB = HERE.parent
BASE = BB.parent
SEED = 20261228
sys.path.insert(0, str(BB / "fix_dec23")); sys.path.insert(0, str(BASE / "extra_pkgs"))
l2 = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)


def fsd50k():
    out = HERE / "new_fsd50k.npz"
    if out.exists(): return
    from step5_download_encode_fsd50k_dev import load_loudest_5s
    T = BB / "overnight_dec23/job2_second_dataset/_tmp"
    locked = json.loads((BB / "fix_dec23/fsd50k_dev_groups_locked.json").read_text())
    classes = [c for g in locked["groups"] for c in g["classes"]]
    used = {f for c in classes for f in c["fnames"]}
    new = defaultdict(list)
    for sp in ("dev", "eval"):
        for r in csv.DictReader(open(T / f"FSD50K.metadata/collection/collection_{sp}.csv")):
            l = [x.strip() for x in r["labels"].split(",") if x.strip()]
            if len(l) == 1 and r["fname"] not in used: new[l[0]].append((sp, r["fname"]))
    rng = np.random.default_rng(SEED + 1)
    recs = []
    for ci, c in enumerate(classes):           # ci equals the v3/v4 class_id
        pool = sorted(new[c["raw_label"]])
        if len(pool) < 5: continue
        recs += [(ci, *pool[i]) for i in sorted(rng.permutation(len(pool))[:24])]
    tmp = HERE / "_tmp_fsd"; tmp.mkdir(exist_ok=True)
    def get(r):
        p = tmp / f"{r[1]}_{r[2]}.wav"
        for a in range(12):
            if p.exists() and p.stat().st_size > 1000: return True
            try:
                q = urllib.request.Request(f"https://huggingface.co/datasets/Fhrozen/FSD50k/resolve/main/clips/{r[1]}/{r[2]}.wav", headers={"User-Agent": "python"})
                p.write_bytes(urllib.request.urlopen(q, timeout=60).read())
            except Exception as e:
                import time; time.sleep(60 if "429" in str(e) else 3 * (a + 1))
        return False
    print("fsd clips to fetch", len(recs), "classes", len({r[0] for r in recs}), flush=True)
    with concurrent.futures.ThreadPoolExecutor(6) as ex: ok = list(ex.map(get, recs))
    print("failed downloads", ok.count(False), flush=True)
    recs = [r for r, o in zip(recs, ok) if o]
    import dasheng
    m = dasheng.dasheng_base().eval().cuda(); X = []
    with torch.no_grad():
        for ci, sp, fn in recs:
            y = load_loudest_5s(tmp / f"{sp}_{fn}.wav")
            d = m(torch.from_numpy(y).float().cuda()[None])[0].float().cpu().numpy()
            step = np.minimum((np.arange(len(d)) * 0.04 / 0.1).astype(int), 49)
            f50 = np.stack([d[step == s].mean(0) for s in range(50)]).astype(np.float16)
            X.append(f50.astype(np.float64).mean(0))
    np.savez_compressed(out, X=l2(np.array(X)).astype(np.float32), y=np.array([r[0] for r in recs]),
                        src=np.array([f"{r[1]}/{r[2]}" for r in recs]), split=np.array([r[1] for r in recs]))
    shutil.rmtree(tmp)


def birdsong(per_bird=40, T=1000, ms=5.0):
    out = HERE / "new_birdsong.npz"
    if out.exists(): return
    sys.path.insert(0, "/home/george-vengrovski/Documents/projects/songmae-song-lab")
    from songmae_lab.annotations import frame_labels, load_annotations, recording_stem
    from songmae_lab.model import SongMAEBackend
    from songmae_lab.spectra import load_spec
    ann = load_annotations("/home/george-vengrovski/Documents/projects/TinyBird/files/annotation jsons/bf_annotations.json")
    S = Path("/media/george-vengrovski/disk2/specs/bengalese_finch_5ms")
    used = {Path(p).name for p in glob.glob(str(BASE / "multi/bf/*/*"))}
    by = defaultdict(list)
    for r in ann["recordings"]:
        s = recording_stem(r); p = S / f"{s}.npy"
        if s not in used and r.get("detected_events") and p.exists() and np.load(p, mmap_mode="r").shape[0] >= T:
            by[r["recording"]["bird_id"]].append(r)
    rng = np.random.default_rng(SEED + 2); be = SongMAEBackend(layers=(5,))
    X, cls, files = [], [], []
    for b in sorted(by):
        rs = sorted(by[b], key=recording_stem)
        for i in rng.permutation(len(rs))[:per_bird]:
            r = rs[i]; stem = recording_stem(r)
            f = be.embed_spectrogram(load_spec(S / f"{stem}.npy")[:, :T], layers=(5,))[0].astype(np.float32)
            a = frame_labels(r, 0, T, ms); i0 = 0
            while i0 < T:                      # contiguous runs, >= 3 frames, exactly as in v3
                j = i0 + 1
                while j < T and a[j] == a[i0]: j += 1
                if a[i0] >= 0 and j - i0 >= 3:
                    X.append(f[i0:j].mean(0)); cls.append(f"{b}_syl{a[i0]}"); files.append(stem)
                i0 = j
    assert not set(files) & used
    names = sorted(set(cls))
    np.savez_compressed(out, X=l2(np.array(X, dtype=np.float64)).astype(np.float32), y=np.array([names.index(c) for c in cls]),
                        src=np.array(files), class_names=np.array(names))


def images():
    out = HERE / "new_images.npz"
    if out.exists(): return
    from torchvision.datasets import CIFAR100
    from transformers import AutoImageProcessor, AutoModel
    t1, t2 = HERE / "_tmp_cifar", HERE / "_tmp_dino"
    ds = CIFAR100(root=str(t1), train=True, download=True)
    tg = np.array(ds.targets); rng = np.random.default_rng(SEED + 3)
    idx = np.concatenate([rng.choice(np.flatnonzero(tg == c), 20, replace=False) for c in range(100)])
    pr = AutoImageProcessor.from_pretrained("facebook/dinov2-base", cache_dir=str(t2))
    m = AutoModel.from_pretrained("facebook/dinov2-base", cache_dir=str(t2)).cuda().eval(); X = []
    with torch.inference_mode():
        for s in range(0, len(idx), 64):
            b = pr(images=[ds[int(i)][0].convert("RGB") for i in idx[s:s + 64]], return_tensors="pt")
            X.append(m(**{k: v.cuda() for k, v in b.items()}).last_hidden_state[:, 0].float().cpu().numpy())
    np.savez_compressed(out, X=l2(np.concatenate(X).astype(np.float64)).astype(np.float32), y=tg[idx],
                        src=np.array([f"train/{i}" for i in idx]), class_names=np.array(ds.classes))
    shutil.rmtree(t1); shutil.rmtree(t2)


if __name__ == "__main__":
    birdsong(); images(); fsd50k()
    for f in sorted(HERE.glob("new_*.npz")):
        d = np.load(f); n = np.bincount(d["y"]); print(f.name, d["X"].shape, "classes", (n > 0).sum(), "per-class min/med/max", n[n > 0].min(), np.median(n[n > 0]), n.max(), "finite", np.isfinite(d["X"]).all())
