import json, numpy as np
from v5_core import *
R = {}
old_fsd = np.load(BB / "fix_dec23/fsd50k_dev_dasheng_feats.npz"); old_b = np.load(BB / "first_contact_v3/sender_songmae_birdsong.npz"); old_i = np.load(BB / "first_contact_v3/sender_dinov2_cifar100.npz")
rng = np.random.default_rng(0)
for n, old in (("fsd50k", old_fsd["dasheng"]), ("birdsong", old_b["X"]), ("images", old_i["X"])):
    t = build_trials(n); rot = rotated(t); ix = t["idx"]
    cr = np.stack([(rot[:, 0] * rot[:, k]).sum(1) for k in (1, 2)], 1); err = np.abs(cr - np.stack([t["cos_match"], t["cos_foil"]], 1)).max()
    mx = float((t["X"][np.unique(ix)] @ l2_norm(old).T).max())
    h = hit(t["cos_match"] - t["cos_foil"]); c = t["class_id"]
    exact = int(((t["X"][np.unique(ix)] @ l2_norm(old).T).max(1) > 1 - 1e-6).sum())
    R[n] = dict(trials=len(ix), classes=len(np.unique(c)), unique_clips=len(np.unique(ix)), rotation_cos_err=float(err), max_cos_to_v3v4_bank=mx, exact_duplicates_of_old=exact,
                cpu_cosine=class_ci(h, c), median_cos_match=float(np.median(t["cos_match"])), median_cos_foil=float(np.median(t["cos_foil"])))
    if n == "fsd50k": R[n]["heldout_half_classes"] = len({x for x in np.unique(c) if x in HELD}); assert not {str(s).split("/")[1] for s in t["src"].ravel()} & set(old_fsd["fnames"])
    # fake responders: always "1" -> 50 everywhere; perfect -> 100/0
    o = np.tile([1., 0., 1.], (len(ix), 1)); f = scores(o, o, t["match_first"], 0.); assert all(abs(f[k].mean() - .5) < 1e-12 for k in ("both_orders", "asked_once"))
    g = np.where(t["match_first"] == 1, 1., -1.); p = lambda m: np.stack([m, 0 * m], 1); f = scores(p(g), p(-g), t["match_first"], 0.); assert f["both_orders"].mean() == f["asked_once"].mean() == 1
# embed() equals v4.rotate_trial_v4 for the same rotation
E = rng.standard_normal((3000, 1800)) + .3; sub = build_subspaces_v4(E, 768, 1); Q = draw_random_orthogonal(768, rng); v = l2_norm(rng.standard_normal((3, 768)))
R["embed_vs_v4_max_diff"] = float(np.abs(embed(v @ Q, sub, 1.5) - v4.rotate_trial_v4(v, sub, rng, scale_mult=1.5, Q=Q)[0]).max())
print(json.dumps(R, indent=1)); (HERE / "unit_tests.json").write_text(json.dumps(R, indent=1))
