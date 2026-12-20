"""LLM axis of the encoder-by-LLM matrix: same stage-1 payloads and prompt, different LLMs.

  pick                 choose the fixed benchmark windows (20 Bengalese finch, 6 zebra finch, 6 canary)
  run <model> [workers] run one LLM over the benchmark windows
  eval                 per-LLM scores on the benchmark windows

The DeepSeek v4.1 flash answers already exist (multi/<species>/<bird>/<stem>/raw.txt) and are reused.
"""
import json
import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from vocab import MS, T, call_llm, parse_units

MULTI = HERE / "multi"
BASE = HERE / "llm_axis"
BASE.mkdir(exist_ok=True)
REF = "opencode-go/deepseek-v4.1-flash"


def tag(model):
    return model.replace("/", "__").replace(":", "_")


def cmd_pick():
    wins = []
    for sp, per_bird in (("bf", 2), ("zf", 1), ("canary", 2)):
        for bird in sorted((MULTI / sp).iterdir()):
            ok = [d for d in sorted(bird.iterdir()) if parse_units(d / "raw.txt") and np.load(d / "arrays.npz")["feat6"].shape[0] >= T]
            idx = np.unique(np.linspace(0, len(ok) - 1, per_bird + 2).round().astype(int))[1:-1][:per_bird]
            wins += [str(ok[i].relative_to(MULTI)) for i in idx]
    (BASE / "windows.json").write_text(json.dumps(wins, indent=0))
    print(len(wins), "windows")


def windows():
    return [MULTI / w for w in json.loads((BASE / "windows.json").read_text())]


def out_path(model, d):
    if model == REF:
        return d / "raw.txt"
    return BASE / tag(model) / ("__".join(d.relative_to(MULTI).parts) + ".txt")


def cmd_run(model, workers=3):
    (BASE / tag(model)).mkdir(exist_ok=True)
    todo = [d for d in windows() if not parse_units(out_path(model, d))]
    log = open(BASE / tag(model) / "times.jsonl", "a")

    def run(d):
        t0 = time.time()
        ok = call_llm(d, "spans.json", (d / "prompt.txt").read_text(), out_path(model, d),
                      lambda p: parse_units(p) is not None, timeout=1500, attempts=1, model=model)
        return d, ok, time.time() - t0

    fails = 0
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(run, d) for d in todo]
        for i, fut in enumerate(as_completed(futs), 1):
            d, ok, dt = fut.result()
            log.write(json.dumps({"window": str(d.relative_to(MULTI)), "ok": bool(ok), "seconds": round(dt, 1)}) + "\n")
            log.flush()
            fails += not ok
            print(f"{model} {i}/{len(todo)} ok={bool(ok)} {dt:.0f}s", flush=True)
            if i >= 6 and fails == i:      # model not usable: stop instead of burning calls
                for f in futs:
                    f.cancel()
                print(model, "ABORT: first calls all failed", flush=True)
                break
    print("RUN_DONE", model, flush=True)


def score(units, annot):
    from sklearn.metrics import adjusted_rand_score as ari, normalized_mutual_info_score as nmi

    llm = np.full(T, -1)
    labs = sorted({l for _, _, l in units})
    for a, b, l in units:
        llm[a:b] = labs.index(l)
    voiced = annot >= 0
    both = voiced & (llm >= 0)
    if both.sum() < 30:
        return None
    return dict(nmi=nmi(annot[both], llm[both]), ari=ari(annot[both], llm[both]),
                nmi_all=nmi(annot[voiced], llm[voiced]),            # frames the LLM left unlabelled count as one extra class
                iou=both.sum() / (voiced | (llm >= 0)).sum(), letters=len(labs), types=len(set(annot[voiced].tolist())))


def cmd_eval():
    models = [REF] + sorted(p.name.replace("__", "/", 1) for p in BASE.iterdir() if p.is_dir())
    wins = windows()
    annots = {d: np.load(d / "arrays.npz")["annot"] for d in wins}
    out = {}
    print(f"{'LLM':<40} {'answered':>8} {'NMI':>6} {'ARI':>6} {'NMI all':>8} {'IoU':>5} {'letters/types':>14} {'median s':>9} | NMI bf / zf / canary")
    for m in models:
        real = next((p for p in [m, m.replace("_", ":")] if True), m)
        rows, by_sp = [], {}
        for d in wins:
            path = d / "raw.txt" if m == REF else BASE / tag(m) / ("__".join(d.relative_to(MULTI).parts) + ".txt")
            if not path.exists():
                path = BASE / m.replace("/", "__") / ("__".join(d.relative_to(MULTI).parts) + ".txt")
            u = parse_units(path)
            s = score(u, annots[d]) if u else None
            if s:
                rows.append(s)
                by_sp.setdefault(d.relative_to(MULTI).parts[0], []).append(s["nmi"])
        tfile = BASE / m.replace("/", "__") / "times.jsonl"
        secs = [json.loads(l)["seconds"] for l in tfile.read_text().splitlines() if json.loads(l)["ok"]] if tfile.exists() else []
        if not rows:
            print(f"{m:<40} {0:>8}")
            continue
        mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        out[m] = dict(mean, answered=len(rows), of=len(wins), median_seconds=float(np.median(secs)) if secs else None,
                      by_species={k: float(np.mean(v)) for k, v in by_sp.items()})
        sp = " / ".join(f"{np.mean(by_sp[k]):.2f}" if k in by_sp else "  - " for k in ("bf", "zf", "canary"))
        print(f"{m:<40} {len(rows):>5}/{len(wins)} {mean['nmi']:>6.3f} {mean['ari']:>6.3f} {mean['nmi_all']:>8.3f} {mean['iou']:>5.2f} "
              f"{mean['letters']:>6.1f}/{mean['types']:<6.1f} {np.median(secs) if secs else float('nan'):>9.0f} | {sp}")
    (HERE / "out" / "llm_axis.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "pick":
        cmd_pick()
    elif sys.argv[1] == "run":
        cmd_run(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3)
    else:
        cmd_eval()
