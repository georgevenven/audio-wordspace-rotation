"""Fixed BEFORE any test vector is scored. (a) option bias = median of logit(1)-logit(2) over 2,000 random-vector
triplets, per model x question x vector size; (b) the two questions on 50 real-word triplets. No audio, birdsong or images."""
import sys, json
from v5_core import *
from step1_words_check_v4 import build_word_abx_50
mk = sys.argv[1]; keep = "--keep" in sys.argv
model, tok, spec = v4.load_llm_v4(mk)
r = Runner(model, tok, spec["placeholder"], spec["batch_size"]); E = model.model.embed_tokens.weight.detach().float().cpu().numpy(); print("parity", r.parity(), flush=True)
out = {"scale": spec["locked_scale_mult"], "bias": {}, "words": {}}
for dim in (768, 1536):
    V = embed(random_triplets(dim), build_subspaces_v4(E, dim, SUBSPACE_SEED), spec["locked_scale_mult"])
    for q in QUESTIONS:
      for rn, sfx in readouts(mk, tok):
        tag = "" if rn == "v3v4" else "_answer"; o = r.score_vecs(q, V, suffix=sfx); m = o[:, 0] - o[:, 1]; b = float(np.median(m[:1000]))   # halves only to report stability
        out["bias"][f"{q}_{dim}{tag}"] = dict(bias=float(np.median(m)), bias_first_half=b, bias_second_half=float(np.median(m[1000:])), sd=float(m.std()),
                                         option1_rate_raw=float((m > 0).mean()), digit_top_token=float(o[:, 2].mean()))
W = build_word_abx_50(); mf = np.array([1 - t["true_slot_o1"] for t in W]); c = np.array([t["class_id"] for t in W])
for q in QUESTIONS:
  for rn, sfx in readouts(mk, tok):
    o1 = r.score_words(q, [(t["x"], t["candA"], t["candB"]) for t in W], suffix=sfx); o2 = r.score_words(q, [(t["x"], t["candB"], t["candA"]) for t in W], suffix=sfx)
    s = scores(o1, o2, mf, 0.); out["words"][q + ("" if rn == "v3v4" else "_answer")] = {k: float(s[k].mean()) for k in ("both_orders", "asked_once")} | {"digit_top_token": float((o1[:, 2].mean() + o2[:, 2].mean()) / 2)}
(HERE / f"calib_{mk}.json").write_text(json.dumps(out, indent=1)); print(mk, json.dumps(out, indent=1), flush=True)
v4.unload_llm_v4(model, tok, mk, delete_temp_cache=not keep)
