"""CPU-only audit of the original 600 BEANS-Next episodes in question/ against all 202,048 tokens."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys, time, csv, json
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bridge"))
sys.path.insert(0, str(ROOT / "tools/llama/gguf-py"))
sys.path.insert(0, str(ROOT / "orient"))
sys.path.insert(0, str(ROOT / "induction"))
sys.path.insert(0, str(ROOT / "span"))

import gguf
from token_check import Vocabulary
from glimmer import MODEL
import arrange
from run import dataset, independent
from geometry import directions, change

t0 = time.monotonic()
reader = gguf.GGUFReader(str(ROOT / "models" / MODEL))
emb_tensor = next(t for t in reader.tensors if t.name == "token_embd.weight")
n_vocab = emb_tensor.data.shape[0]
E = np.empty((n_vocab, 6656), dtype=np.float32)
for i in range(0, n_vocab, 8192):
    E[i:i+8192] = gguf.dequantize(emb_tensor.data[i:i+8192], emb_tensor.tensor_type)
norms = np.linalg.norm(E, axis=1)
E_unit = E / np.maximum(norms[:, None], 1e-12)
print(f"Dequantized {E.shape} in {time.monotonic()-t0:.2f}s")

paired_rows = {}
with (ROOT / "question/paired.csv").open() as f:
    for row in csv.DictReader(f):
        if row["encoder"] == "pooled" and row["domain"] != "zebra":
            paired_rows[(row["domain"], row["id"])] = row

anchors_arr = arrange.vocab()[:4]
results = {}

with Vocabulary() as v:
    for mode in ["rigid", "translated"]:
        q_vecs, r_vecs, meta = [], [], []
        for g, k, idx, x in dataset():
            if g == "zebra":
                continue
            h = independent(x, "centered")
            u = change(h, "span", directions(h[:4]))
            frame = arrange.Carrier(u[:4], anchors_arr)
            r = frame.place(u)
            slots = r.astype(np.float32) * (5 * arrange.NATIVE) if mode == "rigid" else frame.translate(r).astype(np.float32)
            q_vecs.append(slots[4])
            r_vecs.append(slots[:4])
            meta.append((g, k, paired_rows[(g, k)], slots))

        Q_unit = np.stack(q_vecs)
        Q_unit = Q_unit / np.linalg.norm(Q_unit, axis=1, keepdims=True)
        q_sims = Q_unit @ E_unit.T
        q_top1 = q_sims.argmax(axis=1)
        q_top1_cos = q_sims[np.arange(600), q_top1]

        R_unit = np.stack(r_vecs).reshape(-1, 6656)
        R_unit = R_unit / np.linalg.norm(R_unit, axis=1, keepdims=True)
        r_sims = R_unit @ E_unit.T
        r_top1 = r_sims.argmax(axis=1).reshape(600, 4)

        q_tok_counts = Counter(v.piece(int(t)).decode(errors="replace") for t in q_top1)
        r_tok_counts = Counter(v.piece(int(t)).decode(errors="replace") for t in r_top1.ravel())

        # Categories of episodes
        exact_unique_match = []   # q_top1 == r_top1[nn] and unique among refs
        tied_ref_cell = []        # q_top1 == r_top1[nn] AND at least one other ref has same #1 token!
        wrong_ref_cell = []       # q_top1 != r_top1[nn] AND q_top1 in r_top1 (query snapped to a WRONG ref's word!)
        other_word_cell = []      # q_top1 not in r_top1 at all
        any_dup_refs = 0

        for i, (g, k, row, slots) in enumerate(meta):
            nn = int(row["nearest"])
            truth = int(row["truth"])
            pred = int(row[f"{mode}_complete"])
            qt = int(q_top1[i])
            rts = [int(x) for x in r_top1[i]]
            if len(set(rts)) < 4:
                any_dup_refs += 1
            matches = [j for j, rt in enumerate(rts) if rt == qt]
            rec = dict(
                domain=g, id=k, nn=nn, truth=truth, pred=pred,
                agrees_nn=(pred == nn), correct_truth=(pred == truth),
                q_tok=v.piece(qt).decode(errors="replace"),
                r_toks=[v.piece(rt).decode(errors="replace") for rt in rts],
                q_cos_top1=float(q_top1_cos[i]),
            )
            if nn in matches and len(matches) == 1:
                exact_unique_match.append(rec)
            elif nn in matches and len(matches) >= 2:
                tied_ref_cell.append(rec)
            elif len(matches) >= 1 and nn not in matches:
                wrong_ref_cell.append(rec)
            else:
                other_word_cell.append(rec)

        def summ(lst):
            n = len(lst)
            if n == 0:
                return dict(n=0, agrees_nn=0, agrees_nn_rate=None, correct_truth=0, correct_truth_rate=None)
            ag = sum(x["agrees_nn"] for x in lst)
            ct = sum(x["correct_truth"] for x in lst)
            return dict(n=n, agrees_nn=ag, agrees_nn_rate=ag/n, correct_truth=ct, correct_truth_rate=ct/n)

        # Also check pairs of episodes with the EXACT same 4 ref tokens in same order, or same ref audio files
        res = dict(
            n=600,
            q_top1_counts=dict(q_tok_counts.most_common(15)),
            r_top1_counts=dict(r_tok_counts.most_common(15)),
            q_top1_unique=len(q_tok_counts),
            r_top1_unique=len(r_tok_counts),
            episodes_with_duplicate_ref_top1=any_dup_refs,
            exact_unique_match=summ(exact_unique_match),
            tied_ref_cell=summ(tied_ref_cell),
            wrong_ref_cell=summ(wrong_ref_cell),
            other_word_cell=summ(other_word_cell),
            non_unique_match=summ(tied_ref_cell + wrong_ref_cell + other_word_cell),
            examples_tied=tied_ref_cell[:5],
            examples_wrong_cell=wrong_ref_cell[:5],
        )
        results[mode] = res
        print(f"\n=== Original 600 BEANS-Next ({mode}) ===")
        print("  q_top1_counts:", res["q_top1_counts"])
        print("  r_top1_counts:", res["r_top1_counts"])
        print("  episodes with >=2 refs sharing #1 token:", any_dup_refs)
        print("  exact_unique_match:", res["exact_unique_match"])
        print("  tied_ref_cell (query & >=2 refs incl nearest share #1 word):", res["tied_ref_cell"])
        print("  wrong_ref_cell (query #1 word == WRONG ref's #1 word!):", res["wrong_ref_cell"])
        print("  other_word_cell (query #1 word not in any ref):", res["other_word_cell"])
        print("  ALL non-unique-match combined:", res["non_unique_match"])

(OUT / "original_600_audit.json").write_text(json.dumps(results, indent=2) + "\n")
print("Saved original_600_audit.json")
