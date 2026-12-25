"""Calibration only (random vectors, real words): which token does the model actually answer with? Uses no test vector."""
import sys, json
from collections import Counter
from v5_core import *
from step1_words_check_v4 import build_word_abx_50
mk = sys.argv[1]; model, tok, spec = v4.load_llm_v4(mk)
r = Runner(model, tok, spec["placeholder"], spec["batch_size"]); E = model.model.embed_tokens.weight.detach().float().cpu().numpy()
out = {"v3v4_ids": [r.opt_ids["1"], r.opt_ids["2"]], "answer_start_ids": [tok.encode(k, add_special_tokens=False)[-1] for k in "12"]}
W = build_word_abx_50(); mf = np.array([1 - t["true_slot_o1"] for t in W])
V = embed(random_triplets(768), build_subspaces_v4(E, 768, SUBSPACE_SEED), spec["locked_scale_mult"])
for q in QUESTIONS:
    o = r.score_vecs(q, V); top = Counter(tok.convert_ids_to_tokens(int(i)) for i in o[:, 5])
    o1 = r.score_words(q, [(t["x"], t["candA"], t["candB"]) for t in W]); o2 = r.score_words(q, [(t["x"], t["candB"], t["candA"]) for t in W])
    out[q] = dict(random_top_tokens=top.most_common(6), words_top_tokens=Counter(tok.convert_ids_to_tokens(int(i)) for i in np.r_[o1[:, 5], o2[:, 5]]).most_common(6))
    for n, c in (("v3v4", 0), ("answer_start", 3)):
        m = o[:, c] - o[:, c + 1]; s = scores(o1[:, c:], o2[:, c:], mf, 0.)
        out[q][n] = dict(random_bias=float(np.median(m)), random_sd=float(m.std()), option1=float((m > 0).mean()), words_both_orders=float(s["both_orders"].mean()), words_asked_once=float(s["asked_once"].mean()))
print(json.dumps(out, indent=1)); (HERE / f"diag_tokens_{mk}.json").write_text(json.dumps(out, indent=1))
