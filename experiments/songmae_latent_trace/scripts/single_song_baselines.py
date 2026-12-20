"""Does the LLM add anything within one recording?  Per-window label agreement with human types for:
DeepSeek units, the k-means code spans it was given, and clustering of the encoder frames with no LLM."""
import json, sys, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score as ari, normalized_mutual_info_score as nmi, silhouette_score
from vocab import CORPUS, RAW1, T, MS, parse_units
BASE = Path(__file__).resolve().parent / "multi"

wins = [("bf", d / "arrays.npz", RAW1 / f"{d.name}.txt", d / "spans.json") for d in sorted(CORPUS.iterdir()) if d.is_dir()]
wins += [(d.parent.parent.parent.name, d.parent / "arrays.npz", d.parent / "raw.txt", d) for d in sorted(BASE.glob("*/*/*/spans.json"))]
rows = {}
for sp, ap, rp, sj in wins:
    units = parse_units(rp)
    if not units: continue
    arr = np.load(ap); annot = arr["annot"]
    if arr["feat6"].shape[0] < T or (annot >= 0).sum() < 50 or len(set(annot[annot >= 0].tolist())) < 2: continue
    llm = np.full(T, -1)
    labs = sorted({l for _, _, l in units})
    for a, b, l in units: llm[a:b] = labs.index(l)
    code = np.full(T, -1)
    for s in json.loads(Path(sj).read_text())["code_spans"]:
        code[int(round(s["start_s"] * 1000 / MS)):int(round(s["end_s"] * 1000 / MS))] = int(s["code"][1:])
    voiced = annot >= 0
    X = PCA(16, random_state=0).fit_transform(arr["feat6"].astype(np.float32)[voiced])
    k_true = len(set(annot[voiced].tolist()))
    ward = {k: AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X) for k in range(2, 13)}
    k_sil = max(ward, key=lambda k: silhouette_score(X, ward[k]))
    both = voiced & (llm >= 0)
    if both.sum() < 30: continue
    m = both[voiced]                                   # same frames for every method
    h = annot[both]
    rows.setdefault(sp, []).append([
        nmi(h, llm[both]), ari(h, llm[both]),
        nmi(h, code[both]), ari(h, code[both]),
        nmi(h, ward[k_sil][m]), ari(h, ward[k_sil][m]),
        nmi(h, ward[min(max(k_true, 2), 12)][m]), ari(h, ward[min(max(k_true, 2), 12)][m]),
        both.sum() / voiced.sum(), both.sum() / max((voiced | (llm >= 0)).sum(), 1), len(labs), k_true, k_sil])
print(f"{'':8s} {'n':>4s} | {'DeepSeek':>11s} | {'codes given':>11s} | {'Ward, K by silhouette':>21s} | {'Ward, true K':>12s} | human frames kept | IoU | letters / human types / silhouette K")
for sp, r in rows.items():
    r = np.array(r); m = r.mean(0)
    print(f"{sp:8s} {len(r):4d} | {m[0]:.3f}/{m[1]:.3f} | {m[2]:.3f}/{m[3]:.3f} | {m[4]:.3f}/{m[5]:.3f}{'':10s} | {m[6]:.3f}/{m[7]:.3f}  | {m[8]:.2f}{'':13s} | {m[9]:.2f} | {m[10]:.1f} / {m[11]:.1f} / {m[12]:.1f}")
    print(f"{'':8s} share of windows where DeepSeek NMI > Ward(silhouette K): {(r[:, 0] > r[:, 4]).mean():.2f}; > Ward(true K): {(r[:, 0] > r[:, 6]).mean():.2f}; ARI > Ward(true K): {(r[:, 1] > r[:, 7]).mean():.2f}")
