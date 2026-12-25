"""Debug check after the Gemma scaling bug: rescore the first 200 saved v4 trials with v5 code; compare raw logits with v4's CSV. No new trials."""
import sys, json
from unittest.mock import MagicMock; sys.modules.update({"matplotlib": MagicMock(), "matplotlib.pyplot": MagicMock()})
from v5_core import *
import pandas as pd, run_tests_1_to_5 as t
mk = sys.argv[1]; N = 200; q4 = "less_similar"                       # word for word the v5 "less" question
model, tok, spec = v4.load_llm_v4(mk); r = Runner(model, tok, spec["placeholder"], spec["batch_size"]); par = r.parity()
sub = build_subspaces_v4(model.model.embed_tokens.weight.detach().float().cpu().numpy(), 768, SUBSPACE_SEED)
trs = t.build_fsd50k_abx_and_scrambled(*t.load_fsd50k_dev())[0]["L3_same_class"][:N]; rng = np.random.default_rng(v4.SEED + 11000)
V = np.stack([v4.rotate_trial_v4(np.stack([x["v_x"], x["candA"], x["candB"]]), sub, rng, scale_mult=spec["locked_scale_mult"])[0] for x in trs]).astype(np.float32)
o = np.c_[r.score_vecs("less", V)[:, :2], r.score_vecs("less", V[:, [0, 2, 1]])[:, :2]]
d = pd.read_csv(BB / f"first_contact_v4/per_trial_test1_{mk}.csv"); d = d[(d.level == "L3_same_class") & (d.question == q4)].sort_values("trial_idx")[:N]
assert np.allclose(d["cos_x_candA"], [x["cos_x_candA"] for x in trs], atol=1e-5)
s = d[["l1_o1", "l2_o1", "l1_o2", "l2_o2"]].values; mg = lambda a: ((a[:, 0] - a[:, 1]) - (a[:, 2] - a[:, 3])) / 2
y = np.where(d.true_slot_o1.values == 0, 1, -1)
out = dict(parity=par, trials=N, logit_abs_diff_median=float(np.median(abs(o - s))), logit_abs_diff_max=float(abs(o - s).max()), margin_corr=float(np.corrcoef(mg(o), mg(s))[0, 1]),
           match_pct_v4_saved=float(100 * hit(y * mg(s)).mean()), match_pct_replayed=float(100 * hit(y * mg(o)).mean()))
print(json.dumps(out)); (HERE / f"replay_v4_{mk}.json").write_text(json.dumps(out, indent=1)); v4.unload_llm_v4(model, tok, mk, delete_temp_cache="--keep" not in sys.argv)
