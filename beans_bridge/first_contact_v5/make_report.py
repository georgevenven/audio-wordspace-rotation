"""Fills the REPORT.md tables from results.csv / results.json so no number is typed by hand."""
import csv, json
R = {(r["model"], r["dataset"], r["arm"], r["classes"], r["question"], r["rule"]): r for r in csv.DictReader(open("results.csv"))}; J = json.load(open("results.json"))
c = lambda *k: "{:.1f} [{:.1f}, {:.1f}]".format(*(float(R[k][x]) for x in ("match_pct", "ci_lo", "ci_hi")))
NM = [("gemma2_9b", "intact", "Gemma"), ("llama31_8b", "intact", "Llama"), ("mistral_7b", "intact_answer", "Mistral (answer position)"), ("mistral_7b", "intact", "Mistral (v3/v4 readout)"), ("qwen25_7b", "intact", "Qwen")]
RU = ["both_orders", "asked_once", "asked_once_corrected"]; DS = [("fsd50k", "FSD50K"), ("birdsong", "Birdsong"), ("images", "Images")]
main = "| Dataset | Model | Question | Both orders | Asked once | Asked once, corrected | Picks \"1\" |\n|---|---|---|---|---|---|---|\n"
for d, dn in DS:
    for m, a, n in NM:
        for q in ("more", "less"): main += f"| {dn} | {n} | {q} | " + " | ".join(c(m, d, a, "all", q, ru) for ru in RU) + f" | {float(R[m, d, a, 'all', q, 'asked_once']['option1_pct']):.0f}% |\n"
ver = "| Model | Both orders | Asked once | Asked once, corrected |\n|---|---|---|---|\n"
for m, a, n in NM:
    f = lambda ru: "**pass** (3/3)" if J["primary"][m][a][ru]["model_pass"] else "fail ({}/3)".format(sum(J["primary"][m][a][ru][d]["flip_pass"] for d, _ in DS))
    ver += f"| {n} | " + " | ".join(f(ru) for ru in RU) + " |\n"
hd = "| Dataset | Question | Intact | Top 20 removed | Random 20 removed (mean of 10) | Top 20 − random |\n|---|---|---|---|---|---|\n"; g = lambda v: "{:.1f} [{:.1f}, {:.1f}]".format(*v)
for d, dn in DS:
    for q in ("more", "less"): h = J["heads"][d]["both_orders"][q]; hd += f"| {dn} | {q} | {g(h['intact'])} | {g(h['top20'])} | {g(h['random_mean'])} | {g(h['top20_minus_random'])} |\n"
ho = "| Dataset | Question | Intact, once | Top 20, once | Random, once | Intact, corrected | Top 20, corrected | Random, corrected |\n|---|---|---|---|---|---|---|---|\n"
for d, dn in DS:
    for q in ("more", "less"): ho += f"| {dn} | {q} | " + " | ".join(f"{J['heads'][d][ru][q][k][0]:.1f}" for ru in RU[1:] for k in ("intact", "top20", "random_mean")) + " |\n"
O = {(r["version"], r["file"], r["cell"]): r for r in csv.DictReader(open("v3_v4_asked_once.csv"))}; ms = ["gemma2_9b", "llama31_8b", "mistral_7b", "qwen25_7b"]
def old(v, f, cell):
    z = [O[v, f.format(m), cell] for m in ms]; return " | ".join(f"{r['asked_once_pct'].split()[0]} / {r['both_orders_pct'].split()[0]}" for r in z)
W = " | word_with_mean"
rows = [("v3 FSD50K, identical clip", "v3", "per_trial_abx_{}_fsd50k.csv", "L1_identical" + W), ("v3 FSD50K, same class", "v3", "per_trial_abx_{}_fsd50k.csv", "L3_same_class" + W),
        ("v3 birdsong, same syllable", "v3", "per_trial_task5_{}.csv", "songmae_birdsong | L3_same_class" + W), ("v3 images, same class", "v3", "per_trial_task5_{}.csv", "dinov2_cifar100 | L3_same_class" + W),
        ("v3 text encoder, same class", "v3", "per_trial_task5_{}.csv", "bge_text | L3_same_class" + W),
        ("v4 \"Is X more like Y or Z?\"", "v4", "per_trial_test1_{}.csv", "L3_same_class | more_like"), ("v4 \"less similar\" (scored on the farther clip)", "v4", "per_trial_test1_{}.csv", "L3_same_class | less_similar"),
        ("v4 \"Is X less like Y or Z?\" (scored on the farther clip)", "v4", "per_trial_test1_{}.csv", "L3_same_class | less_like"),
        ("v4 birdsong, foil from same recording", "v4", "per_trial_test4_birdsong_{}.csv", "same_bird_same_rec" + W), ("v4 analogy", "v4", "per_trial_test3_analogy_{}.csv", "analogy_orth" + W)]
ot = "| Result (asked once / both orders) | Gemma | Llama | Mistral | Qwen |\n|---|---|---|---|---|\n" + "".join(f"| {n} | {old(v, f, k)} |\n" for n, v, f, k in rows)
t = open("REPORT.template.md").read()
for k, v in dict(MAIN=main, VERDICT=ver, HEADS=hd, HEADS_ONCE=ho, OLD=ot).items(): t = t.replace("{{" + k + "}}", v.rstrip())
assert "{{" not in t; open("REPORT.md", "w").write(t)
