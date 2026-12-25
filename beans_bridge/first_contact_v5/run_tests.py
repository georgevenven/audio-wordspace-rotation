"""Tests 1-3. Usage: run_tests.py <model> [--keep]. Writes every logit per trial. PROTOCOL.md must already be pushed."""
import sys, json, csv, time
from v5_core import *
from step1_words_check_v4 import build_word_abx_50
from unittest.mock import MagicMock; sys.modules.update({"matplotlib": MagicMock(), "matplotlib.pyplot": MagicMock()})   # v4 file imports it only for plots; broken in this env
from run_test6_gemma_mechanism import build_mcq_prompts
mk = sys.argv[1]; keep = "--keep" in sys.argv; t0 = time.time()
C = json.loads((HERE / f"calib_{mk}.json").read_text())
model, tok, spec = v4.load_llm_v4(mk); assert spec["locked_scale_mult"] == C["scale"]
r = Runner(model, tok, spec["placeholder"], spec["batch_size"]); E = model.model.embed_tokens.weight.detach().float().cpu().numpy(); print("parity", r.parity(), flush=True)
arms = [("intact" if n == "v3v4" else "intact_answer", None, sfx) for n, sfx in readouts(mk, tok)]
if mk == "gemma2_9b":
    arms += [("top20", [(h["layer"], h["head"]) for h in V4_MECH["top20_discovery_heads"]], ())]
    arms += [(f"random{i:02d}", [tuple(h) for h in d], ()) for i, d in enumerate(V4_MECH["random_draws"])]
    assert len(arms) == 12 and all(len(set(h)) == 20 for _, h, _ in arms[1:])
col = [f"o{k}_{n}" for k in (1, 2) for n in ("logit1", "logit2", "digit_top", "top_token")]
f = (HERE / f"per_trial_{mk}.csv").open("w", newline=""); w = csv.writer(f)
w.writerow(["dataset", "arm", "question", "trial", "class_id", "match_first", "cos_match", "cos_foil", "src_x", "src_match", "src_foil"] + col)
def put(ds, arm, q, tr, a, b):
    for i in range(len(a)):
        w.writerow([ds, arm, q, i, tr["class_id"][i], tr["match_first"][i], f"{tr['cos_match'][i]:.6f}", f"{tr['cos_foil'][i]:.6f}", *tr["src"][i]] +
                   [f"{x:.6f}" if j < 2 else int(x) for o in (a, b) for j, x in enumerate(o[i])])
    f.flush()
for name in DATASETS:
    tr = build_trials(name); rot = rotated(tr); mf = tr["match_first"][:, None, None] == 1
    x, m, z = rot[:, :1], rot[:, 1:2], rot[:, 2:3]; A, B = np.where(mf, m, z), np.where(mf, z, m)
    sub = build_subspaces_v4(E, rot.shape[2], SUBSPACE_SEED)
    V1, V2 = (embed(np.concatenate([x, p, q], 1), sub, spec["locked_scale_mult"]) for p, q in ((A, B), (B, A)))
    for arm, heads, sfx in arms:
        for q in QUESTIONS:
            a, b = r.score_vecs(q, V1, heads, sfx), r.score_vecs(q, V2, heads, sfx); put(name, arm, q, tr, a, b)
        print(name, arm, "done", round(time.time() - t0), flush=True)      # no accuracies printed while running
if mk == "gemma2_9b":
    W = build_word_abx_50(); wt = dict(class_id=[t["class_id"] for t in W], match_first=[1 - t["true_slot_o1"] for t in W], cos_match=np.full(len(W), np.nan), cos_foil=np.full(len(W), np.nan), src=[(t["x"], t["candA"], t["candB"]) for t in W])
    P, ans = build_mcq_prompts(r); mc = {}
    for arm, heads, sfx in arms:
        for q in QUESTIONS: put("words", arm, q, wt, r.score_words(q, [(t["x"], t["candA"], t["candB"]) for t in W], heads), r.score_words(q, [(t["x"], t["candB"], t["candA"]) for t in W], heads))
        hm = {}
        for l, h in heads or []: hm.setdefault(l, []).append(h)
        mc[arm] = [int(k) for k in np.argmax(r.score_text_prompts(P, ["1", "2", "3", "4"], head_ablation_map=hm or None), 1) == ans]
    (HERE / "gemma_mcq50.json").write_text(json.dumps(mc))
f.close(); print("DONE", mk, round(time.time() - t0), flush=True); v4.unload_llm_v4(model, tok, mk, delete_temp_cache=not keep)
