"""Step 5a — Extract feature banks for the 4 OTHER SENDERS (Task 5):
  1. SongMAE on birdsong      -> sender_songmae_birdsong.npz       (1536-D, multi/bf/bird0..9/*/arrays.npz)
  2. DINOv2 on images         -> sender_dinov2_cifar100.npz        (768-D, facebook/dinov2-base on CIFAR-100 test)
  3. Sentence encoder on text -> sender_bge_text.npz               (768-D, BAAI/bge-base-en-v1.5 on banking77 / 20newsgroups)
  4. UNTRAINED Dasheng control-> sender_untrained_dasheng_esc50.npz(768-D, random-init dasheng_base on ESC-50 WAVs)
Deletes all temporary raw image/dataset/model caches immediately to preserve disk space!
"""
import gc
import glob
import json
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

V3_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(V3_DIR))

from v3_core import BASE, SEED, l2_norm


def extract_songmae_birdsong():
    out_p = V3_DIR / "sender_songmae_birdsong.npz"
    if out_p.exists():
        print("[5a-1] sender_songmae_birdsong.npz already exists, skipping.", flush=True)
        return
    print("\n=== [5a-1] Extracting SongMAE birdsong syllable features ===", flush=True)
    rng = np.random.default_rng(SEED + 5001)
    bf_files = sorted(glob.glob(str(BASE / "multi" / "bf" / "bird*" / "*" / "arrays.npz")))
    by_class = defaultdict(list)  # (bird, syl_id) -> list of (file_idx, vec_1536)

    for f_idx, p in enumerate(bf_files):
        bird = Path(p).parts[-3]
        d = np.load(p)
        feat = d["feat6"].astype(np.float32)  # (1000, 1536)
        annot = d["annot"]
        i = 0
        n = len(annot)
        while i < n:
            lab = int(annot[i])
            j = i + 1
            while j < n and int(annot[j]) == lab:
                j += 1
            if lab > 0 and (j - i) >= 3:
                v = feat[i:j].mean(axis=0)
                if np.isfinite(v).all() and np.linalg.norm(v) > 1e-8:
                    by_class[(bird, lab)].append((f_idx, v))
            i = j

    # Keep all (bird, syl) classes with >= 20 segments, cap at 40 segments/class (spreading across recordings)
    eligible = sorted([k for k, segs in by_class.items() if len(segs) >= 20])
    X_list, y_list, fid_list, names = [], [], [], []
    for ci, k in enumerate(eligible):
        segs = by_class[k]
        # Group by file_idx and round-robin sample so segments span distinct recordings!
        by_f = defaultdict(list)
        for fi, v in segs:
            by_f[fi].append(v)
        fkeys = list(by_f.keys())
        rng.shuffle(fkeys)
        for fk in fkeys:
            rng.shuffle(by_f[fk])
        chosen = []
        ptrs = {fk: 0 for fk in fkeys}
        while len(chosen) < min(40, len(segs)):
            progressed = False
            for fk in fkeys:
                if ptrs[fk] < len(by_f[fk]):
                    chosen.append((fk, by_f[fk][ptrs[fk]]))
                    ptrs[fk] += 1
                    progressed = True
                    if len(chosen) >= 40:
                        break
            if not progressed:
                break
        for fi, v in chosen:
            X_list.append(v)
            y_list.append(ci)
            fid_list.append(fi)
        names.append(f"{k[0]}_syl{k[1]}")

    X = l2_norm(np.stack(X_list, axis=0)).astype(np.float32)
    y = np.array(y_list, dtype=np.int64)
    fids = np.array(fid_list, dtype=np.int64)
    np.savez_compressed(out_p, X=X, y=y, file_id=fids, class_names=np.array(names))
    print(f"  Saved {out_p}: X={X.shape}, n_classes={len(names)}", flush=True)


def extract_dinov2_cifar100():
    out_p = V3_DIR / "sender_dinov2_cifar100.npz"
    if out_p.exists():
        print("[5a-2] sender_dinov2_cifar100.npz already exists, skipping.", flush=True)
        return
    print("\n=== [5a-2] Extracting DINOv2 (facebook/dinov2-base) on CIFAR-100 test ===", flush=True)
    tmp_cifar = V3_DIR / "_tmp_cifar100"
    tmp_dino = V3_DIR / "_tmp_dinov2"
    try:
        from torchvision.datasets import CIFAR100
        from transformers import AutoImageProcessor, AutoModel

        ds = CIFAR100(root=str(tmp_cifar), train=False, download=True)
        rng = np.random.default_rng(SEED + 5002)
        chosen_classes = sorted(rng.choice(100, size=50, replace=False).tolist())
        by_c = defaultdict(list)
        for idx, tgt in enumerate(ds.targets):
            if tgt in chosen_classes:
                by_c[tgt].append(idx)

        imgs, y_list, names = [], [], []
        for new_ci, orig_c in enumerate(chosen_classes):
            idxs = rng.choice(by_c[orig_c], size=20, replace=False)
            for idx in idxs:
                img, _ = ds[int(idx)]
                imgs.append(img.convert("RGB"))
                y_list.append(new_ci)
            names.append(ds.classes[orig_c])

        proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base", cache_dir=str(tmp_dino))
        model = AutoModel.from_pretrained("facebook/dinov2-base", cache_dir=str(tmp_dino)).cuda().eval()

        feats = []
        bs = 64
        with torch.inference_mode():
            for s in range(0, len(imgs), bs):
                batch = proc(images=imgs[s : s + bs], return_tensors="pt")
                batch = {k: v.cuda() for k, v in batch.items()}
                out = model(**batch).last_hidden_state[:, 0, :]  # CLS token (B, 768)
                feats.append(out.float().cpu().numpy())
        X = l2_norm(np.concatenate(feats, axis=0)).astype(np.float32)
        y = np.array(y_list, dtype=np.int64)
        np.savez_compressed(out_p, X=X, y=y, class_names=np.array(names))
        print(f"  Saved {out_p}: X={X.shape}, n_classes={len(names)}", flush=True)
        del model, proc
        gc.collect()
        torch.cuda.empty_cache()
    finally:
        for p in [tmp_cifar, tmp_dino]:
            if p.exists():
                shutil.rmtree(p, ignore_errors=True)
                print(f"  [disk cleanup] deleted {p}", flush=True)


def extract_bge_text():
    out_p = V3_DIR / "sender_bge_text.npz"
    if out_p.exists():
        print("[5a-3] sender_bge_text.npz already exists, skipping.", flush=True)
        return
    print("\n=== [5a-3] Extracting sentence encoder (BAAI/bge-base-en-v1.5) on multi-class text ===", flush=True)
    tmp_bge = V3_DIR / "_tmp_bge"
    tmp_ds = V3_DIR / "_tmp_text_ds"
    try:
        from datasets import load_dataset
        from transformers import AutoModel, AutoTokenizer

        rng = np.random.default_rng(SEED + 5003)
        dataset_used = None
        texts_by_c = defaultdict(list)
        label_names = None

        try:
            ds = load_dataset("mteb/banking77", split="test", cache_dir=str(tmp_ds))
            dataset_used = "mteb/banking77"
            for row in ds:
                t = str(row["text"]).strip()
                if len(t) >= 10:
                    texts_by_c[int(row["label"])].append(t)
            feat_lbl = ds.features["label"]
            label_names = feat_lbl.names if hasattr(feat_lbl, "names") else [f"intent_{i}" for i in range(max(texts_by_c.keys()) + 1)]
        except Exception as e1:
            print(f"  mteb/banking77 failed ({e1}), trying SetFit/20_newsgroups...", flush=True)
            ds = load_dataset("SetFit/20_newsgroups", split="test", cache_dir=str(tmp_ds))
            dataset_used = "SetFit/20_newsgroups"
            lbl_text_map = {}
            for row in ds:
                t = str(row["text"]).strip()
                if len(t) >= 30:
                    li = int(row["label"])
                    texts_by_c[li].append(t[:1000])
                    lbl_text_map[li] = str(row.get("label_text", f"group_{li}"))
            label_names = [lbl_text_map.get(i, f"group_{i}") for i in range(max(texts_by_c.keys()) + 1)]

        elig = sorted([c for c, ts in texts_by_c.items() if len(ts) >= 20])
        if len(elig) > 50:
            elig = sorted(rng.choice(elig, size=50, replace=False).tolist())
        texts, y_list, names = [], [], []
        for new_ci, orig_c in enumerate(elig):
            chosen = rng.choice(len(texts_by_c[orig_c]), size=20, replace=False)
            for idx in chosen:
                texts.append(texts_by_c[orig_c][int(idx)])
                y_list.append(new_ci)
            names.append(str(label_names[orig_c]))

        tok = AutoTokenizer.from_pretrained("BAAI/bge-base-en-v1.5", cache_dir=str(tmp_bge))
        model = AutoModel.from_pretrained("BAAI/bge-base-en-v1.5", cache_dir=str(tmp_bge)).cuda().eval()

        feats = []
        bs = 64
        with torch.inference_mode():
            for s in range(0, len(texts), bs):
                enc = tok(texts[s : s + bs], padding=True, truncation=True, max_length=256, return_tensors="pt")
                enc = {k: v.cuda() for k, v in enc.items()}
                out = model(**enc).last_hidden_state[:, 0, :]  # BGE-v1.5 CLS pooling
                feats.append(out.float().cpu().numpy())

        X = l2_norm(np.concatenate(feats, axis=0)).astype(np.float32)
        y = np.array(y_list, dtype=np.int64)
        np.savez_compressed(out_p, X=X, y=y, class_names=np.array(names), dataset_name=np.array(dataset_used))
        print(f"  Saved {out_p} ({dataset_used}): X={X.shape}, n_classes={len(names)}", flush=True)
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()
    finally:
        for p in [tmp_bge, tmp_ds]:
            if p.exists():
                shutil.rmtree(p, ignore_errors=True)
                print(f"  [disk cleanup] deleted {p}", flush=True)


def extract_untrained_dasheng_esc50():
    out_p = V3_DIR / "sender_untrained_dasheng_esc50.npz"
    if out_p.exists():
        print("[5a-4] sender_untrained_dasheng_esc50.npz already exists, skipping.", flush=True)
        return
    print("\n=== [5a-4] Extracting UNTRAINED (random-init) Dasheng on ESC-50 WAVs ===", flush=True)
    from dasheng.pretrained.pretrained import Dasheng

    # Instantiate completely UNTRAINED Dasheng-Base architecture (random weights, ZERO pretrained checkpoint!)
    torch.manual_seed(SEED + 5004)
    np.random.seed(SEED + 5004)
    model = Dasheng(
        embed_dim=768,
        outputdim=None,
        patch_size=(64, 4),
        patch_stride=(64, 4),
        input_channels=1,
        target_length=1008,
        depth=12,
        num_heads=12,
    ).cuda().eval()

    esc_meta = np.load(BASE / "esc" / "feats.npz", allow_pickle=True)
    files = [str(f) for f in esc_meta["files"]]
    y = esc_meta["target"].astype(np.int64)
    classes = [str(c) for c in esc_meta["classes"]]
    audio_dir = Path("/home/george-vengrovski/Documents/data/zero_shot_tasks/esc50/ESC-50-master/audio")

    wavs = []
    for fn in files:
        wav, sr = sf.read(str(audio_dir / fn), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        t = torch.from_numpy(wav)
        if sr != 16000:
            t = torchaudio.functional.resample(t, sr, 16000)
        # Pad/crop to 5.0 s (80,000 samples)
        if len(t) < 80000:
            t = torch.nn.functional.pad(t, (0, 80000 - len(t)))
        else:
            t = t[:80000]
        wavs.append(t)

    feats = []
    bs = 64
    with torch.inference_mode():
        for s in range(0, len(wavs), bs):
            batch = torch.stack(wavs[s : s + bs], dim=0).cuda()
            out = model(batch)  # (B, T, 768)
            feats.append(out.mean(dim=1).float().cpu().numpy())

    X = l2_norm(np.concatenate(feats, axis=0)).astype(np.float32)
    np.savez_compressed(out_p, X=X, y=y, class_names=np.array(classes))
    print(f"  Saved {out_p}: X={X.shape}, n_classes={len(classes)}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    t0 = time.time()
    extract_songmae_birdsong()
    extract_dinov2_cifar100()
    extract_bge_text()
    extract_untrained_dasheng_esc50()
    print(f"\nALL 4 SENDER FEATURE BANKS READY in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
