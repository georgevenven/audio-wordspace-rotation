"""Shared pieces for the non-birdsong per-recording tasks (diarization, phones, music structure).

Every task reduces a recording to step features (n_steps, D) plus a log-mel at the same step rate, then
reuses the birdsong stage-1 machinery unchanged: k-means codes -> mode smoothing -> code spans ->
span-by-span cosine similarity -> spans.json. The LLM answers {"units": [{start_s, end_s, label}]}.
"""
import json
import os
import re
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
REPO = Path("/home/george-vengrovski/Documents/projects/songmae-song-lab")
DATA = Path("/home/george-vengrovski/Documents/data/zero_shot_tasks")
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(REPO))
sys.path.insert(2, str(HERE / "extra_pkgs"))
from vocab import call_llm, parse_json

MODEL = os.environ.get("LLM_MODEL", "opencode-go/deepseek-v4.1-flash")
RAW = os.environ.get("RAW_NAME", "raw.txt")
TAIL = """
Output ONLY a JSON object, no prose, no code fences:
{"units": [{"start_s": 0.0, "end_s": 0.0, "label": "A"}, ...]}

Do not run any tools or read any other files; answer directly from the attached input only.
"""


def step_logmel(y, sr, step_s, n_mels=128):
    """Log-mel (dB) averaged over each step: (n_mels, n_steps)."""
    import librosa

    hop = int(round(sr * 0.01))
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=1024 if sr >= 32000 else 512, hop_length=hop, power=2.0,
                                         n_mels=n_mels, fmin=20, fmax=sr // 2)
    per = int(round(step_s / 0.01))
    n = mel.shape[1] // per
    mel = mel[:, :n * per].reshape(n_mels, n, per).mean(2)
    return (10 * np.log10(mel + 1e-10)).astype(np.float32)


def build_payload(feat, mel, k, half_width, min_steps, step_ms, title, fit=None, n_pca=64, seed=0):
    """Codes + spans + span similarity, exactly as the birdsong stage 1. Returns (payload, spans, code)."""
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from songmae_lab.prep import build_span_payload, code_spans, smooth_mode
    from songmae_lab.ssm import similarity_matrix

    n = min(len(feat), mel.shape[1])
    feat, mel = feat[:n].astype(np.float32), mel[:, :n]
    src = feat if fit is None else fit
    pca = PCA(min(n_pca, src.shape[0] - 1, src.shape[1]), whiten=True, random_state=seed).fit(src)
    km = KMeans(k, n_init=5, random_state=seed).fit(pca.transform(src))
    code = km.predict(pca.transform(feat))
    spans = code_spans(smooth_mode(code, k, half_width=half_width), k, min_frames=min_steps)
    payload = build_span_payload(mel, spans, similarity_matrix(feat), k, title, n, step_ms)
    return payload, spans, code


def write_window(d, payload, prompt, **arrays):
    from songmae_lab.prep import write_spans_json

    d.mkdir(parents=True, exist_ok=True)
    write_spans_json(d / "spans.json", payload)
    (d / "prompt.txt").write_text(prompt)
    np.savez(d / "arrays.npz", **arrays)


def parse_units_s(path):
    """LLM answer -> [(start_s, end_s, label)] or None."""
    d = parse_json(path)
    if not d or not isinstance(d.get("units"), list) or not d["units"]:
        return None
    out = []
    for u in d["units"]:
        try:
            a, b = float(u["start_s"]), float(u["end_s"])
        except Exception:
            continue
        if b > a:
            out.append((a, b, str(u["label"])))
    return out or None


def label_dirs(dirs, workers=12, timeout=1800, attempts=2, model=None, out_name="raw.txt"):
    todo = [d for d in dirs if not parse_units_s(d / out_name)]
    print("to label:", len(todo), flush=True)

    def run(d):
        t0 = time.time()
        ok = call_llm(d, "spans.json", (d / "prompt.txt").read_text(), d / out_name,
                      lambda p: parse_units_s(p) is not None, timeout=timeout, attempts=attempts, model=model or MODEL)
        return d, ok, time.time() - t0

    with ThreadPoolExecutor(workers) as ex:
        for i, fut in enumerate(as_completed([ex.submit(run, d) for d in todo]), 1):
            d, ok, dt = fut.result()
            print(f"{i}/{len(todo)} {d.name} attempt={ok} {dt:.0f}s", flush=True)
    print("LABEL_DONE", flush=True)


def grid_labels(units, n, step_s):
    """Units in seconds -> integer label per grid step (-1 = unlabelled) and the label names."""
    names = sorted({l for _, _, l in units})
    g = np.full(n, -1)
    for a, b, l in units:
        g[max(0, int(round(a / step_s))):min(n, int(round(b / step_s)))] = names.index(l)
    return g, names


def hungarian_hits(pred, truth):
    """Frames correct under the best one-to-one mapping of predicted labels to true labels."""
    from scipy.optimize import linear_sum_assignment

    pu, tu = np.unique(pred), np.unique(truth)
    m = np.array([[np.sum((pred == a) & (truth == b)) for b in tu] for a in pu])
    r, c = linear_sum_assignment(-m)
    return int(m[r, c].sum())


def boundary_prf(pred, ref, tol):
    """Precision, recall, F1 for boundary times (seconds), one-to-one matching within tol."""
    pred, ref = sorted(pred), sorted(ref)
    used, hit = set(), 0
    for p in pred:
        best = None
        for j, r in enumerate(ref):
            if j not in used and abs(p - r) <= tol and (best is None or abs(p - r) < abs(p - ref[best])):
                best = j
        if best is not None:
            used.add(best)
            hit += 1
    pr = hit / len(pred) if pred else 0.0
    rc = hit / len(ref) if ref else 0.0
    return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)


def ward_labels(x, k, n_pca=16, seed=0):
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.decomposition import PCA

    z = PCA(min(n_pca, len(x) - 1, x.shape[1]), random_state=seed).fit_transform(x)
    return AgglomerativeClustering(n_clusters=max(1, min(k, len(x))), linkage="ward").fit_predict(z)


def ward_silhouette(x, ks=range(2, 9), n_pca=16, seed=0):
    from sklearn.metrics import silhouette_score

    best = None
    for k in ks:
        if k >= len(x):
            break
        lab = ward_labels(x, k, n_pca, seed)
        s = silhouette_score(x, lab, metric="cosine")
        if best is None or s > best[0]:
            best = (s, lab)
    return best[1] if best else np.zeros(len(x), int)
