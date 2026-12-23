"""Job 2a (overnight_dec23): Build and lock fixed 10-way FSD50K eval test groups
(single clear leaf label, classes >= 20 clips, fixed seed=20261223), plus clean
per-group concept exclusions against our 300 AudioLDM2 synthetic concepts.
Committed and pushed BEFORE any scoring!
"""
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BASE = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
OUT = BASE / "beans_bridge" / "overnight_dec23" / "job2_second_dataset"
TMP = OUT / "_tmp"
SEED = 20261223

# Clean natural-English prompt names for all FSD50K leaf classes (preserving exact meaning)
CLEAN_NAME_OVERRIDES = {
    "Zipper_(clothing)": "zipper",
    "Male_speech_and_man_speaking": "man speaking",
    "Female_speech_and_woman_speaking": "woman speaking",
    "Child_speech_and_kid_speaking": "child speaking",
    "Burping_and_eructation": "burping",
    "Crumpling_and_crinkling": "crumpling and crinkling",
    "Whoosh_and_swoosh_and_swish": "whoosh",
    "Scratching_(performance_technique)": "turntable scratching",
    "Packing_tape_and_duct_tape": "packing tape",
    "Walk_and_footsteps": "footsteps",
    "Coin_(dropping)": "coin dropping",
    "Cutlery_and_silverware": "cutlery and silverware",
    "Chink_and_clink": "chink and clink",
    "Dishes_and_pots_and_pans": "dishes and pans",
    "Drawer_open_or_close": "drawer sliding",
    "Cupboard_open_or_close": "cupboard door",
    "Waves_and_surf": "ocean waves",
    "Chewing_and_mastication": "chewing",
    "Frying_(food)": "frying food",
    "Ratchet_and_pawl": "ratchet",
    "Rain_on_surface": "rain",
    "Water_tap_and_faucet": "water faucet",
    "Velcro_and_hook_and_loop_fastener": "velcro",
    "Chirp_and_tweet": "chirping birds",
    "Tick-tock": "clock ticking",
    "Hi-hat": "hi-hat cymbal",
}


def clean_fsd_label(raw):
    if raw in CLEAN_NAME_OVERRIDES:
        return CLEAN_NAME_OVERRIDES[raw]
    s = raw.replace("_and_", " and ").replace("_", " ").lower()
    s = re.sub(r"\s*\([^)]*\)", "", s).strip()
    return s


# Hand-curated conservative lexical/acoustic stem exclusion map per FSD50K class
# (in addition to automatic word-stem overlap and Qwen L8 semantic cosine filter!)
EXTRA_SYNONYMS = {
    "Electric_guitar": ["guitar", "strumming", "riff", "banjo", "ukulele", "mandolin", "balalaika", "sitar", "shamisen"],
    "Acoustic_guitar": ["guitar", "strumming", "banjo", "ukulele", "mandolin", "balalaika", "lute", "zither", "dulcimer"],
    "Bass_guitar": ["bass", "guitar", "double bass"],
    "Double_bass": ["double bass", "cello", "bass guitar", "viola", "erhu"],
    "Zipper_(clothing)": ["zipper", "velcro", "curtain"],
    "Fart": ["fart", "burp", "whoopee"],
    "Glockenspiel": ["glockenspiel", "xylophone", "marimba", "vibraphone", "celesta", "kalimba", "music box", "steel drum", "triangle"],
    "Computer_keyboard": ["keyboard", "typewriter", "typing", "click", "stapler", "puncher"],
    "Screaming": ["scream", "shriek", "screech", "yell", "groan", "whimper", "opera"],
    "Chirp_and_tweet": ["bird", "chirp", "tweet", "magpie", "eagle", "hawk", "owl", "parrot", "peacock", "seagull", "kookaburra", "loon", "duck", "flamingo", "penguin", "turkey", "woodpecker"],
    "Hi-hat": ["hi-hat", "cymbal", "tambourine", "maracas", "cabasa", "drum"],
    "Crash_cymbal": ["cymbal", "gong", "hi-hat", "tambourine", "drum"],
    "Male_speech_and_man_speaking": ["speech", "speaking", "talk", "rap", "murmur", "crowd", "audience", "choir", "chant", "voice", "beatbox"],
    "Female_speech_and_woman_speaking": ["speech", "speaking", "talk", "rap", "murmur", "crowd", "audience", "choir", "chant", "voice", "opera"],
    "Child_speech_and_kid_speaking": ["speech", "speaking", "talk", "child", "baby", "whimper", "crowd", "murmur"],
    "Burping_and_eructation": ["burp", "groan", "grunt", "throat"],
    "Camera": ["camera", "shutter", "click", "snap", "switch", "latch", "buckl"],
    "Crumpling_and_crinkling": ["crinkl", "crumpl", "foil", "plastic bag", "paper", "cardboard", "book pages", "velcro", "tape"],
    "Whoosh_and_swoosh_and_swish": ["whoosh", "swish", "whip", "swing", "wind", "wipers", "jump rope", "golf club", "arrow"],
    "Crackle": ["crackle", "bacon", "frying", "popping", "bursting", "twigs", "branch", "fire", "bubble wrap", "static", "geiger"],
    "Writing": ["writing", "chalk", "marker", "eraser", "paper", "scratching"],
    "Gong": ["gong", "cymbal", "bell", "chime", "ding", "stalactite", "tuning fork", "triangle"],
    "Tearing": ["tear", "rip", "tape", "velcro", "paper", "cardboard", "bubble wrap"],
    "Finger_snapping": ["snap", "finger", "clap", "knuckle", "click", "tap"],
    "Scratching_(performance_technique)": ["scratch", "scrape", "guiro", "file rasping", "cheese grater"],
    "Tick-tock": ["tick", "metronome", "pendulum", "blinker", "geiger", "clock"],
    "Squeak": ["squeak", "squeal", "screech", "whistle", "brake", "hinge", "creak", "balloon"],
    "Harmonica": ["harmonica", "accordion", "bagpipes", "kazoo", "oboe", "clarinet", "melodica"],
    "Knock": ["knock", "gavel", "tap", "thump", "hammer", "pounding", "woodpecker", "drum"],
    "Cowbell": ["cowbell", "bell", "gong", "triangle", "ding", "chime", "cymbal"],
    "Packing_tape_and_duct_tape": ["tape", "velcro", "ripping", "zipper", "plastic bag"],
    "Meow": ["cat", "cougar", "lion", "meow", "purr"],
    "Purr": ["cat", "cougar", "lion", "purr", "motor", "hum"],
    "Trumpet": ["trumpet", "bugle", "cornet", "trombone", "tuba", "saxophone", "horn", "fog signal"],
    "Hammer": ["hammer", "gavel", "nail gun", "pickaxe", "chisel", "pounding", "jackhammer", "rivet"],
    "Slam": ["slam", "thump", "crash", "bang", "door", "drawer", "shutter", "punch"],
    "Printer": ["printer", "copier", "scanner", "fax", "paper"],
    "Female_singing": ["singing", "opera", "choir", "humming", "chanting", "vocal"],
    "Male_singing": ["singing", "opera", "choir", "humming", "chanting", "throat singing", "vocal", "rap"],
    "Walk_and_footsteps": ["footstep", "walking", "galloping", "skiing", "skates", "running", "treadmill"],
    "Run": ["run", "footstep", "galloping", "treadmill", "skateboard"],
    "Machine_gun": ["gun", "pistol", "rivet", "nail gun", "jackhammer", "firework", "geiger"],
    "Giggle": ["laugh", "giggle", "cheering", "whimper", "kookaburra"],
    "Harp": ["harp", "zither", "dulcimer", "kalimba", "lute", "guitar", "piano"],
    "Sawing": ["saw", "chainsaw", "grinder", "lathe", "file rasping", "drill", "chopping"],
    "Coin_(dropping)": ["coin", "marble", "billiard", "domino", "dice", "pebbles", "metal"],
    "Bark": ["dog", "coyote", "wolf", "bark", "yipping", "seal"],
    "Cutlery_and_silverware": ["cutlery", "silverware", "knife", "dishes", "chopping", "stirring", "grater", "metal", "coin"],
    "Keys_jangling": ["key", "coin", "tambourine", "maracas", "rattl", "chime", "chain"],
    "Crushing": ["crush", "ice crusher", "crumbling", "chewing", "rockslide", "grinding", "mortar", "pepper mill"],
    "Mechanical_fan": ["fan", "blender", "compressor", "escalator", "conveyor", "treadmill", "shaver", "drill", "hair dryer", "wind"],
    "Tambourine": ["tambourine", "maracas", "cabasa", "hi-hat", "cymbal", "rattle", "vibraslap"],
    "Microwave_oven": ["microwave", "oven", "timer", "beep", "ding", "hum"],
    "Shatter": ["shatter", "glass", "crash", "bowling", "ice", "ceramic"],
    "Sneeze": ["sneeze", "blowing nose", "cough", "throat clearing", "hiss", "spray"],
    "Chink_and_clink": ["chink", "clink", "coin", "glass", "ceramic", "billiard", "domino", "marble", "triangle"],
    "Synthesizer": ["synthesizer", "theremin", "electric organ", "modem", "dial tone"],
    "Skateboard": ["skateboard", "roller skates", "shopping cart", "suitcase", "wheelbarrow", "rolling"],
    "Scissors": ["scissor", "snip", "bolt cutter", "shears", "zipper", "stapler"],
    "Flute": ["flute", "piccolo", "ocarina", "recorder", "whistling", "clarinet", "oboe", "pan flute"],
    "Dishes_and_pots_and_pans": ["dish", "pan", "pot", "spoon", "kettle", "frying", "boiling", "cutlery", "ceramic"],
    "Clapping": ["clap", "applause", "snapping", "cheering", "slap", "spanking", "chest beating"],
    "Bicycle_bell": ["bicycle", "bell", "ding", "ringing", "chime", "triangle", "elevator", "oven timer"],
    "Tabla": ["tabla", "bongo", "conga", "djembe", "cajon", "taiko", "timpani", "tom drum", "bass drum", "drum"],
    "Bass_drum": ["drum", "taiko", "timpani", "bongo", "conga", "djembe", "cajon", "tabla", "thump"],
    "Wind_chime": ["chime", "bell", "glockenspiel", "triangle", "stalactite", "vibraphone", "music box"],
    "Accordion": ["accordion", "harmonica", "bagpipes", "organ", "hurdy gurdy"],
    "Yell": ["yell", "scream", "cheering", "roaring", "crowd", "stadium", "groan", "shriek"],
    "Drawer_open_or_close": ["drawer", "sliding", "shutter", "curtain", "foosball", "door"],
    "Cupboard_open_or_close": ["cupboard", "drawer", "door", "latch", "sliding", "slam"],
    "Typewriter": ["typewriter", "keyboard", "printer", "stapler", "cash register", "click"],
    "Ringtone": ["ringtone", "telephone", "phone", "dial tone", "busy phone", "beeping", "ding", "alarm", "morse", "crosswalk"],
    "Gasp": ["gasp", "sigh", "shush", "breath", "whimper", "groan"],
    "Sigh": ["sigh", "gasp", "shush", "groan", "whimper", "wind"],
    "Waves_and_surf": ["wave", "surf", "river", "rapids", "creek", "ocean", "oar", "paddling", "waterfall"],
    "Tap": ["tap", "knock", "finger tapping", "gavel", "domino", "pool cue", "ping pong", "woodpecker", "thump"],
    "Chewing_and_mastication": ["chewing", "crunchy", "lip smacking", "grinding", "crushing"],
    "Frying_(food)": ["frying", "bacon", "boiling", "hissing", "sizzling", "geothermal", "geyser", "pressure cooker"],
    "Ratchet_and_pawl": ["ratchet", "wrench", "parking brake", "winch", "pulley", "bicycle chain", "bicycle spokes", "geiger"],
    "Rattle": ["rattle", "rattlesnake", "maracas", "cabasa", "vibraslap", "kelp", "pebbles", "dice", "tambourine"],
    "Rain_on_surface": ["rain", "creek", "river", "rapids", "spray", "aerosol", "frying", "static", "sand sliding"],
    "Stream": ["stream", "creek", "river", "rapids", "bubbling", "hot spring", "boiling", "oar", "paddling"],
    "Buzz": ["buzz", "shaver", "kazoo", "drone", "hum", "didgeridoo", "bagpipes", "grinder", "drill", "saw"],
    "Toilet_flush": ["flush", "rapids", "creek", "geyser", "steam", "bubbling", "boiling", "hissing", "air brake"],
    "Boom": ["boom", "frozen lake", "avalanche", "earthquake", "glacier", "thunder", "bass drum", "taiko", "timpani", "pistol", "crash"],
    "Water_tap_and_faucet": ["faucet", "water", "creek", "river", "rapids", "spray", "bubbling", "boiling", "pressure cooker"],
    "Cricket": ["cricket", "cicada", "rattlesnake", "chittering", "chattering", "buzz", "maracas"],
    "Velcro_and_hook_and_loop_fastener": ["velcro", "tape", "ripping", "zipper", "scratching"],
    "Church_bell": ["bell", "gong", "chime", "ding", "triangle", "stalactite", "vibraphone"],
    "Hiss": ["hiss", "steam", "geyser", "geothermal", "pressure cooker", "air brake", "sandblaster", "welding", "cobra", "alligator", "badger", "aerosol", "spray", "shushing", "kettle"],
    "Hair_dryer": ["dryer", "wind", "hissing", "steam", "sandblaster", "blender", "shaver", "fan", "static"],
}


def main():
    # 1. Load FSD50K collection_eval & gt_eval
    coll_map = {}
    with open(TMP / "FSD50K.metadata/collection/collection_eval.csv") as f:
        for row in csv.DictReader(f):
            coll_map[row["fname"]] = [x.strip() for x in row["labels"].split(",") if x.strip()]

    gt_map = {}
    ancestors = set()
    parent_by_leaf = defaultdict(Counter)
    with open(TMP / "FSD50K.ground_truth/eval.csv") as f:
        for row in csv.DictReader(f):
            fn = row["fname"]
            gl = [x.strip() for x in row["labels"].split(",") if x.strip()]
            gt_map[fn] = gl
            cl = coll_map[fn]
            if len(cl) == 1:
                leaf = cl[0]
                anc = [x for x in gl if x != leaf]
                for x in anc:
                    ancestors.add(x)
                if anc:
                    # Immediate parent is the first ancestor listed after leaf in FSD50K gt_eval
                    parent_by_leaf[leaf][anc[0]] += 1

    # Single clear leaf clips: len(coll_labels)==1 AND label not an ancestor of another class
    clips_by_class = defaultdict(list)
    for fn, cl in coll_map.items():
        if len(cl) == 1 and cl[0] not in ancestors:
            clips_by_class[cl[0]].append(fn)

    elig = sorted([(c, len(fns)) for c, fns in clips_by_class.items() if len(fns) >= 20], key=lambda x: (-x[1], x[0]))
    print(f"Eligible true single-leaf FSD50K eval classes (>=20 clips): {len(elig)}", flush=True)

    # Sort deterministically by class name, shuffle with fixed seed=20261223, partition into 9 disjoint 10-way groups (90 classes; 1 leftover dropped cleanly)
    elig_names = sorted([c for c, _ in elig])
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(elig_names))
    shuffled_classes = [elig_names[i] for i in perm]
    n_groups = len(shuffled_classes) // 10
    used_classes = shuffled_classes[: n_groups * 10]
    dropped_leftover = shuffled_classes[n_groups * 10 :]

    # Cap at 40 clips/class (deterministic seed) if >40? No, keep ALL eval clips (20-132/class, class-macro averaged so n=90 classes!)
    groups = []
    total_clips = 0
    same_parent_pairs_total = 0
    for g in range(n_groups):
        g_classes = used_classes[g * 10 : (g + 1) * 10]
        g_parents = {}
        by_parent = defaultdict(list)
        g_records = []
        for c in g_classes:
            par = parent_by_leaf[c].most_common(1)[0][0] if parent_by_leaf[c] else "ROOT"
            g_parents[c] = par
            by_parent[par].append(c)
            fns = sorted(clips_by_class[c])
            total_clips += len(fns)
            g_records.append({
                "raw_label": c,
                "prompt_name": clean_fsd_label(c),
                "immediate_parent": par,
                "n_clips": len(fns),
                "fnames": fns,
            })
        # Record same-parent pairs inside this 10-way group (if >=2 classes share immediate parent)
        pairs = []
        for par, clist in sorted(by_parent.items()):
            if par != "ROOT" and len(clist) >= 2:
                # Take all unordered pairs within this parent (or disjoint pairs if >2)
                for i in range(len(clist)):
                    for j in range(i + 1, len(clist)):
                        pairs.append({"parent": par, "c0": clist[i], "c1": clist[j],
                                      "name0": clean_fsd_label(clist[i]), "name1": clean_fsd_label(clist[j])})
        same_parent_pairs_total += len(pairs)
        groups.append({
            "group_id": g,
            "classes": g_records,
            "same_parent_pairs": pairs,
        })

    # Load 300 synthetic concepts & compute per-group lexical + conservative exclusion masks
    meta300 = json.loads((BASE / "beans_bridge" / "concept_scaling_tta" / "concepts_300_audited.json").read_text())
    concepts_300 = [x["concept"] if isinstance(x, dict) else x for x in meta300["concepts_300"]]

    def tokenize_stems(s):
        toks = re.findall(r"[a-z]+", s.lower())
        stop = {"and", "or", "the", "of", "on", "in", "a", "an", "sound", "playing", "hitting", "striking"}
        stems = set()
        for t in toks:
            if t in stop or len(t) <= 2:
                continue
            stems.add(t)
            if len(t) >= 5 and t.endswith("ing"):
                stems.add(t[:-3])
            if len(t) >= 4 and t.endswith("s"):
                stems.add(t[:-1])
        return stems

    concept_stems = [tokenize_stems(c) for c in concepts_300]

    for grp in groups:
        dropped = []
        kept = []
        group_raws = [r["raw_label"] for r in grp["classes"]]
        group_pnames = [r["prompt_name"] for r in grp["classes"]]
        group_stems = set()
        extra_pats = []
        for raw, pn in zip(group_raws, group_pnames):
            group_stems |= tokenize_stems(pn)
            for pat in EXTRA_SYNONYMS.get(raw, []):
                extra_pats.append((pat.lower(), raw))
        for idx, cname in enumerate(concepts_300):
            clow = cname.lower()
            reasons = []
            # Stem overlap
            overlap = concept_stems[idx] & group_stems
            if overlap:
                reasons.append(f"stem:{sorted(overlap)}")
            # Conservative synonym/sound-alike match
            for pat, raw in extra_pats:
                if pat in clow:
                    reasons.append(f"syn({raw}):{pat}")
                    break
            if reasons:
                dropped.append({"idx": idx, "concept": cname, "reasons": reasons})
            else:
                kept.append(idx)
        grp["lexical_excluded_count"] = len(dropped)
        grp["lexical_kept_count"] = len(kept)
        grp["lexical_kept_idx"] = kept
        grp["lexical_dropped"] = dropped
        print(f"  Group {grp['group_id']}: {[r['prompt_name'] for r in grp['classes']]} | pairs={len(grp['same_parent_pairs'])} | kept300={len(kept)}/300", flush=True)

    manifest = {
        "dataset": "FSD50K_eval",
        "filter_rule": "Exact single clear leaf label in collection_eval.csv (label never appears as ancestor in eval.csv), classes with >= 20 eval clips",
        "seed": SEED,
        "n_eligible_classes": len(elig),
        "n_groups": n_groups,
        "n_used_classes": len(used_classes),
        "dropped_leftover_class": dropped_leftover,
        "total_eval_clips": total_clips,
        "total_same_parent_pairs": same_parent_pairs_total,
        "groups": groups,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    # Save full manifest (with fnames) + compact git-friendly group list (without per-clip fnames? Actually 4065 fnames is only ~60KB! Keep it all!)
    (OUT / "fsd50k_groups_locked.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nLocked {n_groups} disjoint 10-way groups ({len(used_classes)} classes, {total_clips} clips, {same_parent_pairs_total} same-parent pairs).", flush=True)


if __name__ == "__main__":
    main()
