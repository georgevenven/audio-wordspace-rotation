"""ESC-10 with a compact between-sample format: top-3 neighbour lists instead of a similarity matrix.

  build   esc/nb/<batch>/<condition>/{episode.json,prompt.txt} + meta.json
  eval    accuracy of every answer file found (answer_<model>.txt)
Conditions: NA = top-3 neighbours + acoustic descriptor strings; A = descriptors only; N = neighbours only.
Batches: the existing 30-clip episodes esc10_00/01 (to compare with the matrix format) and two 100-clip batches.
"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from esc_task import HEAD, F_ACOUSTIC, T_NAME, SILENT_DB, clip_embeddings, digits, answer, EPI
NB = HERE / "esc" / "nb"
F_NB = """- "neighbours": the three other clips in this batch that are most similar to this clip according to a frozen audio encoder, written as id:similarity (cosine similarity of clip embeddings, between -1 and 1). Clips that are the same kind of sound tend to list each other, and chains of mutual neighbours form groups.
"""
T_GROUP = """- Use the neighbour lists to find groups of clips that are the same kind of sound.
"""

def prompt(cond, n, labels):
    p = HEAD.format(n=n, k=len(labels), labels=", ".join(labels)) + "\nFields of each clip:\n"
    p += (F_NB if "N" in cond else "") + (F_ACOUSTIC if "A" in cond else "")
    p += "\nTask:\n" + (T_GROUP if "N" in cond else "")
    p += T_NAME.format(or_group=" or group of clips" if "N" in cond else "", acoustic_hint=", plus pitch range and noisy versus tonal quality" if "A" in cond else "")
    return p

def payload(cond, f, idx, enc="dasheng"):
    silent = f["level"][idx] < SILENT_DB
    clips = [{"id": f"c{i + 1:02d}" if len(idx) < 100 else f"c{i + 1:03d}"} for i in range(len(idx))]
    if "N" in cond:
        e = clip_embeddings(f[enc][idx].astype(np.float32), silent)
        s = e @ e.T - 2 * np.eye(len(idx))
        for c, row in zip(clips, s):
            c["neighbours"] = " ".join(f"{clips[j]['id']}:{row[j]:.2f}" for j in np.argsort(-row)[:3])
    if "A" in cond:
        lev = np.clip(9 + np.ceil(f["level"][idx] / 6.0), 0, 9)
        frq = np.digitize(f["centroid"][idx], [125, 250, 500, 1000, 2000, 4000, 8000])
        ton = np.clip(np.round((f["tonal"][idx] - 5.0) / 5.0), 0, 9)
        for c, a, b, d in zip(clips, digits(lev, silent), digits(frq, silent), digits(ton, silent)):
            c.update(level=a, freq=b, tonal=d)
    return {"step_s": 0.1, "clip_s": 5.0, "clips": clips}

def build():
    f = np.load(HERE / "esc" / "feats.npz")
    y, classes = f["target"], [str(c) for c in f["classes"]]
    ten = sorted(set(y[f["esc10"]].tolist()))
    batches = {}
    for name in ("esc10_00", "esc10_01"):
        m = json.loads((EPI / name / "meta.json").read_text())
        batches[name] = (np.array(m["clips"]), m["labels"])
    for seed in (0, 1):
        rng = np.random.default_rng(100 + seed)
        idx = rng.permutation(np.concatenate([rng.permutation(np.flatnonzero(y == c))[:10] for c in ten]))
        batches[f"big100_{seed}"] = (idx, [classes[c] for c in ten])
    for name, (idx, labels) in batches.items():
        d = NB / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "meta.json").write_text(json.dumps({"clips": idx.tolist(), "labels": labels, "truth": [classes[t] for t in y[idx]]}))
        for cond in ("NA", "A", "N"):
            c = d / cond
            c.mkdir(exist_ok=True)
            (c / "episode.json").write_text(json.dumps(payload(cond, f, idx), separators=(",", ":")).replace('},{"id"', '},\n{"id"'))
            (c / "prompt.txt").write_text(prompt(cond, len(idx), labels).replace('{"labels": {"c01": "<label>", "c02": "<label>"}}', '{"labels": {"<clip id>": "<label>", ...}}'))
        print(name, len(idx), {c: (d / c / "episode.json").stat().st_size for c in ("NA", "A", "N")})

def evaluate():
    from scipy.optimize import linear_sum_assignment
    for d in sorted(NB.iterdir()):
        m = json.loads((d / "meta.json").read_text()); truth = m["truth"]; n = len(truth)
        ids = [f"c{i + 1:02d}" if n < 100 else f"c{i + 1:03d}" for i in range(n)]
        for a in sorted(d.glob("*/answer_*.txt")):
            try:
                lab = json.loads(a.read_text()[a.read_text().index("{"):a.read_text().rindex("}") + 1])["labels"]
            except Exception as e:
                print(d.name, a.parent.name, a.name, "unparsable"); continue
            pred = [str(lab.get(i)) for i in ids]
            pu, tu = sorted(set(pred)), sorted(set(truth))
            mat = np.array([[sum(p == x and t == z for p, t in zip(pred, truth)) for z in tu] for x in pu])
            r, c = linear_sum_assignment(-mat)
            print(f"{d.name:10s} {a.parent.name:3s} {a.stem[7:]:14s} accuracy {np.mean([p == t for p, t in zip(pred, truth)]):.2f} | grouping accuracy (best relabelling) {mat[r, c].sum() / n:.2f} | answered {sum(i in lab for i in ids)}/{n} | labels used {len(pu)}")

if __name__ == "__main__":
    build() if sys.argv[1] == "build" else evaluate()
