"""ESC-50 zero-shot classification by a text-only LLM, given a list of labels.

  build            write episodes (clips + label list) and one payload per (encoder, inputs) condition
  label [workers]  run the LLM on every payload without a valid answer
  eval             accuracy per condition, with no-LLM references

Episode sets
  esc10: 12 episodes, 30 clips each = 3 clips of each of the 10 ESC-10 classes, 10 labels offered
  esc50: 12 episodes, 40 random clips each from all 2000, all 50 labels offered

Conditions (encoder, inputs)
  S   encoder only: code strings + code similarity + clip similarity ('.' marks silent steps)
  SA  encoder + simple acoustic descriptors (loudness, spectral centroid band, tonality)
  A   acoustic descriptors only, no encoder
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from vocab import call_llm, parse_json

BASE = HERE / "esc"
EPI = BASE / "episodes"
MODEL = os.environ.get("LLM_MODEL", "opencode-go/deepseek-v4.1-flash")
RAW = os.environ.get("RAW_NAME", "raw.txt")
CONDS = [("songmae", "S"), ("songmae", "SA"), ("dasheng", "S"), ("dasheng", "SA"), ("none", "A")]
K, SEED, LETTERS = 16, 0, "abcdefghijklmnop"
SILENT_DB = -50.0

HEAD = """You are classifying environmental sound recordings without hearing them. There are {n} clips, each 5 seconds long, and each clip contains one kind of sound from this list of {k} labels:
{labels}
A label can apply to several clips, and some labels may apply to no clip.

One input is attached: episode.json. There is NO audio or image input. Every clip is described on a grid of 50 steps of 0.1 s by strings of 50 characters (character i = step i, '.' = silent step).
"""
F_CODES = """- "codes": a discrete code (a-p) from k-means over the frames of a frozen audio encoder. The same letter means a similar encoder state, in any clip. The letters are arbitrary and mean nothing by themselves.
- "code_similarity": 16x16 matrix of encoder cosine similarity between codes, rows/columns in the order a..p.
- "clip_similarity": {n}x{n} matrix of cosine similarity between the clips' encoder embeddings, rows/columns in the order of "clips". High values mean two clips sound alike.
"""
F_ACOUSTIC = """- "level": loudness relative to the loudest step of the same clip. 9 = within 6 dB of the loudest step, each digit lower is 6 dB quieter, 0 = 54 dB or more below.
- "freq": where most of the energy is (spectral centroid): 0 = below 125 Hz, 1 = 125-250 Hz, 2 = 250-500 Hz, 3 = 0.5-1 kHz, 4 = 1-2 kHz, 5 = 2-4 kHz, 6 = 4-8 kHz, 7 = above 8 kHz.
- "tonal": 0 = noise-like (hiss, rumble, crackle), 9 = strongly tonal (clear pitch or harmonics).
"""
T_GROUP = """- Use clip_similarity and shared codes to find clips that are the same kind of sound.
"""
T_NAME = """- Decide which label fits each clip{or_group} from what you know about how these sounds behave: steady texture or separate events, how long the events last, whether they repeat at a regular rate, and how the pattern changes over the 5 seconds{acoustic_hint}.
- Every clip gets exactly one label from the list, spelled exactly as given.

Output ONLY a JSON object, no prose, no code fences, with one entry per clip:
{{"labels": {{"c01": "<label>", "c02": "<label>"}}}}

Do not run any tools or read any other files; answer directly from the attached input only.
"""


def prompt(cond, n, labels):
    p = HEAD.format(n=n, k=len(labels), labels=", ".join(labels)) + "\nFields of each clip:\n"
    if "S" in cond:
        p += F_CODES.format(n=n)
    if "A" in cond:
        p += F_ACOUSTIC
    p += "\nTask:\n" + (T_GROUP if "S" in cond else "")
    p += T_NAME.format(or_group=" or group of clips" if "S" in cond else "",
                       acoustic_hint=", plus pitch range and noisy versus tonal quality" if "A" in cond else "")
    return p


def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


def clip_embeddings(feat, silent):
    """Mean over non-silent steps, centred on the episode mean, unit length."""
    w = (~silent)[..., None].astype(np.float32)
    e = (feat * w).sum(1) / w.sum(1)
    return unit(e - e.mean(0))


def digits(values, silent):
    return ["".join("." if s else str(int(v)) for v, s in zip(row, srow)) for row, srow in zip(values, silent)]


def build_payload(enc, cond, feat, level, centroid, tonal):
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA

    n = len(level)
    silent = level < SILENT_DB
    clips = [{"id": f"c{i + 1:02d}"} for i in range(n)]
    payload = {"step_s": 0.1, "clip_s": 5.0}
    if "S" in cond:
        x = feat[~silent]
        z = PCA(32, whiten=True, random_state=SEED).fit_transform(x)
        code = KMeans(K, n_init=5, random_state=SEED).fit_predict(z)
        # order codes by how often they occur so letter a is the commonest state
        order = np.argsort(-np.bincount(code, minlength=K))
        rank = np.empty(K, int)
        rank[order] = np.arange(K)
        code = rank[code]
        grid = np.full(silent.shape, -1)
        grid[~silent] = code
        for c, row in zip(clips, grid):
            c["codes"] = "".join("." if v < 0 else LETTERS[v] for v in row)
        cen = unit(np.stack([x[code == k].mean(0) for k in range(K)]) - x.mean(0))
        payload["code_similarity"] = np.round((cen @ cen.T).astype(float), 2).tolist()
        e = clip_embeddings(feat, silent)
        payload["clip_similarity"] = np.round((e @ e.T).astype(float), 2).tolist()
    if "A" in cond:
        lev = np.clip(9 + np.ceil(level / 6.0), 0, 9)
        frq = np.digitize(centroid, [125, 250, 500, 1000, 2000, 4000, 8000])
        ton = np.clip(np.round((tonal - 5.0) / 5.0), 0, 9)
        for c, a, b, d in zip(clips, digits(lev, silent), digits(frq, silent), digits(ton, silent)):
            c.update(level=a, freq=b, tonal=d)
    payload["clips"] = clips
    return payload


def cmd_build():
    f = np.load(BASE / "feats.npz")
    target, classes, esc10 = f["target"], [str(c) for c in f["classes"]], f["esc10"]
    rng = np.random.default_rng(SEED)
    episodes = []
    ten = sorted(set(target[esc10].tolist()))
    per_class = {c: rng.permutation(np.flatnonzero(target == c)) for c in ten}
    for ep in range(12):
        idx = np.concatenate([per_class[c][3 * ep:3 * ep + 3] for c in ten])
        episodes.append((f"esc10_{ep:02d}", rng.permutation(idx), [classes[c] for c in ten]))
    perm = rng.permutation(len(target))
    for ep in range(12):
        episodes.append((f"esc50_{ep:02d}", perm[40 * ep:40 * ep + 40], classes))
    for name, idx, labels in episodes:
        d = EPI / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "meta.json").write_text(json.dumps({"clips": idx.tolist(), "labels": labels,
                                                 "truth": [classes[t] for t in target[idx]]}))
        for enc, cond in CONDS:
            c = d / f"{enc}_{cond}"
            c.mkdir(exist_ok=True)
            feat = f[enc][idx].astype(np.float32) if enc != "none" else None
            payload = build_payload(enc, cond, feat, f["level"][idx], f["centroid"][idx], f["tonal"][idx])
            (c / "episode.json").write_text(json.dumps(payload, separators=(",", ":")).replace('},{"id"', '},\n{"id"').replace("],[", "],\n["))
            (c / "prompt.txt").write_text(prompt(cond, len(idx), labels))
    print("BUILD_DONE", len(episodes), "episodes x", len(CONDS), "conditions")


def answer(path, n):
    d = parse_json(path)
    if not d or not isinstance(d.get("labels"), dict):
        return None
    lab = {str(k): str(v) for k, v in d["labels"].items()}
    out = [lab.get(f"c{i + 1:02d}") for i in range(n)]
    return out if sum(o is not None for o in out) >= 0.9 * n else None


def cmd_label(workers=24, only=None):
    todo = []
    for c in sorted(EPI.glob("*/*/episode.json")):
        n = len(json.loads((c.parent.parent / "meta.json").read_text())["clips"])
        if (only is None or c.parent.parent.name.startswith(only)) and not answer(c.parent / "raw.txt", n):
            todo.append((c.parent, n))
    print("to label:", len(todo), flush=True)

    def run(item):
        d, n = item
        import time
        t0 = time.time()
        ok = call_llm(d, "episode.json", (d / "prompt.txt").read_text(), d / "raw.txt", lambda p: answer(p, n) is not None,
                      timeout=1800, attempts=2, model=MODEL)
        return d, ok, time.time() - t0

    done = 0
    with ThreadPoolExecutor(workers) as ex:
        for fut in as_completed([ex.submit(run, t) for t in todo]):
            d, ok, dt = fut.result()
            done += 1
            print(f"{done}/{len(todo)} {d.parent.name}/{d.name} attempt={ok} {dt:.0f}s", flush=True)
    print("LABEL_DONE", flush=True)


def cmd_eval():
    from scipy.optimize import linear_sum_assignment
    from sklearn.cluster import KMeans
    from sklearn.metrics import normalized_mutual_info_score as nmi

    f = np.load(BASE / "feats.npz")
    classes = [str(c) for c in f["classes"]]

    def hungarian(pred, truth):
        pu, tu = sorted(set(pred)), sorted(set(truth))
        m = np.array([[sum(p == a and t == b for p, t in zip(pred, truth)) for b in tu] for a in pu])
        r, c = linear_sum_assignment(-m)
        return m[r, c].sum() / len(truth)

    res = {}
    for setname in ("esc10", "esc50"):
        rows = {}
        for d in sorted(EPI.glob(f"{setname}_*")):
            meta = json.loads((d / "meta.json").read_text())
            idx, labels, truth = np.array(meta["clips"]), meta["labels"], meta["truth"]
            n = len(idx)
            silent = f["level"][idx] < SILENT_DB
            ref = rows.setdefault("_ref", dict(n=0, clap=0, chance=1 / len(labels), km={}))
            ref["n"] += n
            lab_ids = [classes.index(l) for l in labels]
            clap = [labels[i] for i in f["clap"][idx][:, lab_ids].argmax(1)]
            ref["clap"] += sum(a == b for a, b in zip(clap, truth))
            for enc in ("songmae", "dasheng"):
                e = clip_embeddings(f[enc][idx].astype(np.float32), silent)
                km = KMeans(len(set(truth)), n_init=10, random_state=0).fit_predict(e)
                k = ref["km"].setdefault(enc, dict(acc=0.0, nmi=[]))
                k["acc"] += hungarian(km.tolist(), truth) * n
                k["nmi"].append(nmi(truth, km))
            for enc, cond in CONDS:
                pred = answer(d / f"{enc}_{cond}" / RAW, n)
                if pred is None:
                    continue
                r = rows.setdefault(f"{enc}_{cond}", dict(n=0, hit=0, invalid=0, regroup=0.0, nmi=[], episodes=0, per_ep=[]))
                hit = sum(p == t for p, t in zip(pred, truth))
                r["n"] += n
                r["hit"] += hit
                r["invalid"] += sum(p not in labels for p in pred)
                r["regroup"] += hungarian([str(p) for p in pred], truth) * n
                r["nmi"].append(nmi(truth, [str(p) for p in pred]))
                r["episodes"] += 1
                r["per_ep"].append(hit / n)
        ref = rows.pop("_ref")
        print(f"\n== {setname}: chance {ref['chance']:.3f} | CLAP zero-shot (text-audio model, reference) {ref['clap'] / ref['n']:.3f}")
        for enc, k in ref["km"].items():
            print(f"   k-means on {enc} clip embeddings, true K, best possible naming: acc {k['acc'] / ref['n']:.3f}  NMI {np.mean(k['nmi']):.3f}")
        print(f"   {'condition':<12} {'eps':>3} {'clips':>5} {'acc':>6} {'+-':>5} {'grouping acc':>12} {'NMI':>6} {'invalid':>7}")
        for key, r in rows.items():
            se = np.std(r["per_ep"]) / max(1, np.sqrt(len(r["per_ep"])))
            print(f"   {key:<12} {r['episodes']:>3} {r['n']:>5} {r['hit'] / r['n']:>6.3f} {se:>5.3f} {r['regroup'] / r['n']:>12.3f} {np.mean(r['nmi']):>6.3f} {r['invalid']:>7}")
            r.update(acc=r["hit"] / r["n"], se=float(se), grouping_acc=r["regroup"] / r["n"], nmi=float(np.mean(r["nmi"])))
        res[setname] = dict(chance=ref["chance"], clap=ref["clap"] / ref["n"],
                            kmeans={e: dict(acc=k["acc"] / ref["n"], nmi=float(np.mean(k["nmi"]))) for e, k in ref["km"].items()},
                            conditions=rows)
    (HERE / "out" / f"esc_eval_{RAW[:-4]}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        cmd_build()
    elif cmd == "label":
        cmd_label(int(sys.argv[2]) if len(sys.argv) > 2 else 24, sys.argv[3] if len(sys.argv) > 3 else None)
    elif cmd == "eval":
        cmd_eval()
