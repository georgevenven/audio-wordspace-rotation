"""Step 5a (Prep BEFORE ANY real-audio scoring!):
Build and lock fixed 10-way groups for the FRESH TEST on FSD50K dev clips from leaf classes
NOT among the 90 eval classes already used in overnight_dec23/job2_second_dataset/fsd50k_groups_locked.json,
requiring >= 20 single-leaf clips per class.

Zero real audio is downloaded or scored here! This pure-metadata manifest is committed and
pushed BEFORE any real-audio test runs.
"""
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BASE = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
TMP = BASE / "beans_bridge" / "overnight_dec23" / "job2_second_dataset" / "_tmp"
OUT = BASE / "beans_bridge" / "fix_dec23"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261223
MAX_CLIPS_PER_CLASS = 40  # Deterministic cap so total dev clips ~3,600 (multiple of 10 for large classes!)

DEV_CLEAN_OVERRIDES = {
    "Hi-hat": "hi-hat cymbal",
    "Violin_and_fiddle": "violin",
    "Subway_and_metro_and_underground": "subway train",
    "Marimba_and_xylophone": "marimba",
    "Light_engine_(high_frequency)": "small engine",
    "Medium_engine_(mid_frequency)": "medium engine",
    "Sink_(filling_or_washing)": "sink water",
    "Fixed-wing_aircraft_and_airplane": "airplane",
    "Bathtub_(filling_or_washing)": "bathtub water",
    "Traffic_noise_and_roadway_noise": "traffic noise",
    "Telephone_dialing_and_DTMF": "telephone dialing",
    "Bird_flight_and_flapping_wings": "flapping wings",
    "Gull_and_seagull": "seagull",
    "Accelerating_and_revving_and_vroom": "engine revving",
    "Baby_cry_and_infant_cry": "baby crying",
    "Cellphone_buzz_and_vibrating_alert": "phone vibrating",
    "Steel_guitar_and_slide_guitar": "slide guitar",
    "Burst_and_pop": "popping burst",
    "Chopping_(food)": "chopping food",
    "Trickle_and_dribble": "water trickling",
    "Fill_(with_liquid)": "pouring liquid",
    "Chuckle_and_chortle": "chuckle",
    "Crowing_and_cock-a-doodle-doo": "rooster crowing",
    "Electric_shaver_and_electric_razor": "electric shaver",
    "Race_car_and_auto_racing": "race car",
    "Bee_and_wasp_and_etc.": "buzzing bee",
    "Pigeon_and_dove": "pigeon",
    "Police_car_(siren)": "police siren",
    "Wail_and_moan": "wail and moan",
}


def clean_dev_label(raw):
    if raw in DEV_CLEAN_OVERRIDES:
        return DEV_CLEAN_OVERRIDES[raw]
    s = raw.replace("_and_", " and ").replace("_", " ").lower()
    s = re.sub(r"\s*\([^)]*\)", "", s).strip()
    return s


def main():
    locked_eval = json.loads((BASE / "beans_bridge" / "overnight_dec23" / "job2_second_dataset" / "fsd50k_groups_locked.json").read_text())
    used_eval_labels = {c["raw_label"] for g in locked_eval["groups"] for c in g["classes"]}
    assert len(used_eval_labels) == 90

    # Build complete ancestor set from BOTH eval and dev ground truth so ONLY true leaf classes pass!
    ancestors = set()
    parent_by_leaf = defaultdict(Counter)
    for coll_p, gt_p in [
        (TMP / "FSD50K.metadata/collection/collection_eval.csv", TMP / "FSD50K.ground_truth/eval.csv"),
        (TMP / "FSD50K.metadata/collection/collection_dev.csv", TMP / "FSD50K.ground_truth/dev.csv"),
    ]:
        cm = {}
        with open(coll_p) as f:
            for row in csv.DictReader(f):
                cm[row["fname"]] = [x.strip() for x in row["labels"].split(",") if x.strip()]
        with open(gt_p) as f:
            for row in csv.DictReader(f):
                fn = row["fname"]
                gl = [x.strip() for x in row["labels"].split(",") if x.strip()]
                cl = cm[fn]
                if len(cl) == 1:
                    leaf = cl[0]
                    anc = [x for x in gl if x != leaf]
                    for x in anc:
                        ancestors.add(x)
                    if anc:
                        parent_by_leaf[leaf][anc[0]] += 1

    clips_by_class = defaultdict(list)
    with open(TMP / "FSD50K.metadata/collection/collection_dev.csv") as f:
        for row in csv.DictReader(f):
            cl = [x.strip() for x in row["labels"].split(",") if x.strip()]
            if len(cl) == 1 and cl[0] not in ancestors:
                clips_by_class[cl[0]].append(row["fname"])

    # Unused leaf classes NOT among the 90 already used, >= 20 single-leaf dev clips
    elig = sorted([c for c, fns in clips_by_class.items() if c not in used_eval_labels and len(fns) >= 20])
    print(f"Eligible unused true single-leaf FSD50K dev classes (>=20 clips): {len(elig)}", flush=True)

    rng = np.random.default_rng(SEED + 505)
    perm = rng.permutation(len(elig))
    shuffled = [elig[i] for i in perm]
    n_groups = len(shuffled) // 10
    used_classes = shuffled[: n_groups * 10]
    dropped = shuffled[n_groups * 10 :]

    # Verify zero overlap with the 90 eval classes
    assert len(set(used_classes) & used_eval_labels) == 0

    groups = []
    total_clips = 0
    total_pairs = 0
    for g in range(n_groups):
        g_classes = used_classes[g * 10 : (g + 1) * 10]
        by_parent = defaultdict(list)
        recs = []
        for c in g_classes:
            par = parent_by_leaf[c].most_common(1)[0][0] if parent_by_leaf[c] else "ROOT"
            by_parent[par].append(c)
            all_fns = sorted(clips_by_class[c])
            if len(all_fns) > MAX_CLIPS_PER_CLASS:
                rng_c = np.random.default_rng(SEED + 7000 + g * 100 + len(recs))
                sel_idx = np.sort(rng_c.choice(len(all_fns), size=MAX_CLIPS_PER_CLASS, replace=False))
                fns = [all_fns[i] for i in sel_idx]
            else:
                fns = all_fns
            total_clips += len(fns)
            recs.append({
                "raw_label": c,
                "prompt_name": clean_dev_label(c),
                "immediate_parent": par,
                "n_clips_total_dev": len(all_fns),
                "n_clips": len(fns),
                "fnames": fns,
            })
        pairs = []
        for par, clist in sorted(by_parent.items()):
            if par != "ROOT" and len(clist) >= 2:
                for i in range(len(clist)):
                    for j in range(i + 1, len(clist)):
                        pairs.append({
                            "parent": par,
                            "c0": clist[i],
                            "c1": clist[j],
                            "name0": clean_dev_label(clist[i]),
                            "name1": clean_dev_label(clist[j]),
                        })
        total_pairs += len(pairs)
        groups.append({
            "group_id": g,
            "classes": recs,
            "same_parent_pairs": pairs,
        })
        print(f"  Dev Group {g}: {[r['prompt_name'] for r in recs]} | pairs={len(pairs)} | clips={sum(r['n_clips'] for r in recs)}", flush=True)

    manifest = {
        "dataset": "FSD50K_dev_fresh",
        "filter_rule": "Exact single clear leaf label in collection_dev.csv (not an ancestor in eval.csv or dev.csv), NOT among the 90 eval classes in fsd50k_groups_locked.json, >= 20 dev clips per class, deterministically capped at 40 clips/class",
        "seed": SEED + 505,
        "max_clips_per_class": MAX_CLIPS_PER_CLASS,
        "n_eligible_unused_leaf_classes": len(elig),
        "n_groups": n_groups,
        "n_used_classes": len(used_classes),
        "dropped_leftover_classes": dropped,
        "total_dev_clips": total_clips,
        "total_same_parent_pairs": total_pairs,
        "groups": groups,
    }
    out_p = OUT / "fsd50k_dev_groups_locked.json"
    out_p.write_text(json.dumps(manifest, indent=2))
    print(f"\nSaved {out_p}: {n_groups} disjoint 10-way groups ({len(used_classes)} fresh classes, {total_clips} clips, {total_pairs} same-parent pairs)!", flush=True)


if __name__ == "__main__":
    main()
