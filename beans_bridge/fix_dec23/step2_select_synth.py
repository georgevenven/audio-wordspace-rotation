"""Step 2 (beans_bridge/fix_dec23): Fixed Synthetic-Only Selection on ALL 873 Clean Concepts
for Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct (ZERO real audio touched!).

Protocol:
  1. Run FIXED all-10-rotation synthetic Oracle scan across [embed_tokens, L0..L14] on 20
     held-out synthetic concepts (2 disjoint 10-way groups x ALL 10 rotations = 200 queries/layer).
     Readable layers := all layers with synthetic Oracle cal >= 80%.
  2. Partition all 873 clean concepts into 5 fixed folds (seed=20261223); hold out 4 disjoint
     10-way groups per fold = 200 held-out synthetic concepts (20 groups, 10 concepts each).
  3. On CPU (same 5 folds, strictly synthetic): for each readable layer, pick Ridge lambda* from
     [0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0] maximizing held-out synthetic 10-way
     cosine accuracy.
  4. On GPU: across EVERY readable layer (including embed_tokens), compare BOTH
     {Procrustes, Ridge(lam*)} x ALL 13 injection recipes (complete union of stage4 + job4 recipes)
     on all 200 held-out synthetic concepts scored under ALL 10 rotations (2,000 rotation-concept
     queries per cell, exact class-averaged accuracy!).
  5. Lock:
       - Best mid-layer (L0..L_read_max): (method, layer, lam, recipe) maximizing synthetic cal
         (tie-break: raw, then earlier layer)
       - Best input-layer (embed_tokens): (method, lam, recipe) from the EXACT same search!
  6. Text-only prep (ZERO real audio!):
       - For Qwen: extract prompt_ctx reps for the 100 FSD50K-dev text class names and compute
         strict per-group 873-concept exclusion masks for FSD50K-eval (9 groups) and FSD50K-dev
         (10 groups).
       - For Llama: extract prompt_ctx reps for all 873 clean concepts + 50 ESC-50 + 90 FSD50K-eval
         + 100 FSD50K-dev text names and save to llama31_8b_all_text_reps.npz.
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
OUT = BASE / "beans_bridge" / "fix_dec23"
sys.path.insert(0, str(OUT))
sys.path.insert(1, str(BASE / "beans_bridge" / "overnight_dec23" / "job2_second_dataset"))

from eval_core import (
    ALL_RECIPES,
    LLM_CONFIGS,
    RIDGE_LAMBDAS,
    SEED,
    LLMInjector,
    bootstrap_ci,
    cpu_cosine_scores,
    eval_10way_all_rotations,
    eval_10way_all_rotations_multi,
    filter_873_for_group,
    fit_map,
    l2_norm,
    load_873_clean_dasheng_and_qwen,
    project_for_injection,
    tie_aware_hits,
)
from prepare_fsd50k_groups import EXTRA_SYNONYMS

# Additional conservative synonyms for FSD50K dev classes (pure text-only domain knowledge!)
DEV_EXTRA_SYNONYMS = dict(EXTRA_SYNONYMS)
DEV_EXTRA_SYNONYMS.update({
    "Cello": ["cello", "violin", "viola", "double bass", "erhu", "bowed", "string"],
    "Clarinet": ["clarinet", "oboe", "bassoon", "saxophone", "flute", "woodwind"],
    "Saxophone": ["saxophone", "sax", "clarinet", "oboe", "trumpet", "horn"],
    "Alto_saxophone": ["saxophone", "sax", "clarinet", "oboe", "trumpet", "horn"],
    "Soprano_saxophone": ["saxophone", "sax", "clarinet", "oboe", "trumpet", "horn"],
    "Violin_and_fiddle": ["violin", "fiddle", "viola", "cello", "erhu", "bowed"],
    "Oboe": ["oboe", "clarinet", "bassoon", "saxophone", "woodwind"],
    "Bassoon": ["bassoon", "oboe", "clarinet", "tuba", "trombone"],
    "Thunder": ["thunder", "storm", "lightning", "boom", "rumble"],
    "Subway_and_metro_and_underground": ["subway", "metro", "train", "locomotive", "rail", "tram"],
    "Applause": ["applause", "clap", "clapping", "cheering", "crowd", "audience"],
    "Bus": ["bus", "truck", "car", "engine", "motor", "traffic", "vehicle"],
    "Pizzicato": ["pizzicato", "violin", "cello", "harp", "plucked", "banjo", "guitar"],
    "Whispering": ["whisper", "speech", "speaking", "shush", "hush", "murmur"],
    "Sliding_door": ["sliding", "door", "drawer", "shutter", "curtain", "gate"],
    "Marimba_and_xylophone": ["marimba", "xylophone", "vibraphone", "glockenspiel", "kalimba", "mallet"],
    "Light_engine_(high_frequency)": ["engine", "motor", "chainsaw", "lawn mower", "scooter", "drone", "generator"],
    "Medium_engine_(mid_frequency)": ["engine", "motor", "car", "truck", "tractor", "generator", "compressor"],
    "Babbling": ["babbl", "speech", "talk", "murmur", "chatter", "baby"],
    "Crowd": ["crowd", "audience", "cheering", "stadium", "applause", "murmur", "chatter"],
    "Motorcycle": ["motorcycle", "motorbike", "engine", "motor", "revving", "scooter", "car"],
    "Electric_piano": ["piano", "keyboard", "harpsichord", "organ", "synthesizer", "rhodes"],
    "Rhodes_piano": ["piano", "keyboard", "harpsichord", "organ", "synthesizer", "rhodes"],
    "Harpsichord": ["harpsichord", "piano", "harp", "zither", "dulcimer", "lute"],
    "Sink_(filling_or_washing)": ["sink", "water", "faucet", "tap", "pouring", "splash", "drain", "bubbl"],
    "Bathtub_(filling_or_washing)": ["bathtub", "bath", "water", "faucet", "pouring", "splash", "shower"],
    "Howl": ["howl", "wolf", "coyote", "dog", "bark", "whine", "siren"],
    "Didgeridoo": ["didgeridoo", "drone", "bagpipes", "tuba", "horn", "buzz"],
    "Fixed-wing_aircraft_and_airplane": ["airplane", "plane", "jet", "aircraft", "propeller", "helicopter"],
    "Drip": ["drip", "drop", "water", "faucet", "rain", "plop"],
    "Crack": ["crack", "snap", "twig", "branch", "wood", "whip", "crackle", "splinter"],
    "Horse": ["horse", "neigh", "gallop", "hoof", "trot", "clip-clop", "donkey"],
    "Ukulele": ["ukulele", "guitar", "banjo", "mandolin", "balalaika", "lute", "harp"],
    "Cheering": ["cheer", "crowd", "audience", "applause", "stadium", "yell", "shout"],
    "Car_passing_by": ["car", "traffic", "vehicle", "road", "highway", "engine", "whoosh"],
    "Boiling": ["boil", "bubbl", "kettle", "pot", "water", "steam", "simmer", "frying"],
    "Gurgling": ["gurgl", "bubbl", "water", "stream", "brook", "liquid", "drain"],
    "Strum": ["strum", "guitar", "ukulele", "banjo", "mandolin", "harp", "chord"],
    "Timpani": ["timpani", "drum", "taiko", "bass drum", "bongo", "conga", "kettle drum"],
    "Screech": ["screech", "squeal", "squeak", "shriek", "brake", "tire", "scream"],
    "Speech_synthesizer": ["speech", "synthesizer", "robot", "voice", "vocoder", "talking"],
    "Theremin": ["theremin", "synthesizer", "whistle", "sine", "oscillator"],
    "Engine_starting": ["engine", "starter", "ignition", "car", "motor", "crank"],
    "Traffic_noise_and_roadway_noise": ["traffic", "road", "highway", "car", "truck", "vehicle", "street"],
    "Blender": ["blender", "mixer", "food processor", "grinder", "vacuum", "motor", "drill"],
    "Chant": ["chant", "choir", "singing", "humming", "throat singing", "vocal", "opera"],
    "Orchestra": ["orchestra", "symphony", "violin", "cello", "trumpet", "horn", "flute", "music"],
    "Sniff": ["sniff", "sneeze", "nose", "breath", "gasp", "sigh", "inhale"],
    "Telephone_dialing_and_DTMF": ["telephone", "phone", "dial", "dtmf", "beep", "tone", "keypad"],
    "Bird_flight_and_flapping_wings": ["bird", "wing", "flap", "flutter", "pigeon", "duck", "goose"],
    "French_horn": ["horn", "trumpet", "trombone", "tuba", "bugle", "brass"],
    "Gull_and_seagull": ["gull", "seagull", "bird", "squawk", "caw", "crow"],
    "Waterfall": ["waterfall", "river", "rapids", "stream", "creek", "water", "ocean", "rain"],
    "Accelerating_and_revving_and_vroom": ["revving", "engine", "car", "motorcycle", "race car", "motor", "vroom"],
    "Baby_cry_and_infant_cry": ["baby", "infant", "cry", "sob", "wail", "whimper"],
    "Cellphone_buzz_and_vibrating_alert": ["phone", "cellphone", "buzz", "vibrat", "ringtone", "alert"],
    "Vacuum_cleaner": ["vacuum", "hoover", "blower", "hair dryer", "fan", "motor"],
    "Vibraphone": ["vibraphone", "marimba", "xylophone", "glockenspiel", "chime", "bell", "celesta"],
    "Steel_guitar_and_slide_guitar": ["guitar", "slide", "steel", "banjo", "ukulele", "mandolin"],
    "Telephone_bell_ringing": ["telephone", "phone", "bell", "ring", "ringtone", "alarm"],
    "Alarm_clock": ["alarm", "clock", "bell", "ring", "beep", "timer", "buzzer"],
    "Idling": ["idling", "idle", "engine", "motor", "car", "truck", "generator", "hum"],
    "Drum_roll": ["drum", "snare", "timpani", "taiko", "bongo", "conga", "percussion"],
    "Clunk": ["clunk", "thunk", "thump", "knock", "bang", "metal", "slam"],
    "Burst_and_pop": ["burst", "pop", "balloon", "cork", "firecracker", "bubble", "explosion"],
    "Choir": ["choir", "singing", "chant", "opera", "vocal", "humming", "chorus"],
    "Jingle_bell": ["bell", "jingle", "sleigh", "chime", "tambourine", "ding"],
    "Chopping_(food)": ["chop", "cut", "knife", "slice", "dice", "kitchen", "cutting board"],
    "Trickle_and_dribble": ["trickle", "dribble", "drip", "water", "stream", "creek", "faucet", "pour"],
    "Fill_(with_liquid)": ["pour", "fill", "liquid", "water", "glass", "bottle", "gurgle", "splash"],
    "Cash_register": ["cash register", "register", "ding", "bell", "drawer", "coin", "typewriter"],
    "Conversation": ["conversation", "speech", "talk", "chat", "murmur", "crowd", "voice"],
    "Jackhammer": ["jackhammer", "drill", "hammer", "pneumatic", "rivet", "construction", "pounding"],
    "Chuckle_and_chortle": ["chuckle", "laugh", "giggle", "snicker", "chortle"],
    "Crowing_and_cock-a-doodle-doo": ["rooster", "crow", "chicken", "hen", "poultry", "bird"],
    "Snoring": ["snore", "snoring", "breath", "sleep", "grunt", "wheeze"],
    "Yawn": ["yawn", "sigh", "groan", "gasp", "breath", "voice"],
    "Raindrop": ["rain", "raindrop", "drip", "drop", "water", "pitter"],
    "Singing_bowl": ["singing bowl", "bowl", "gong", "bell", "chime", "tuning fork", "hum"],
    "Tick": ["tick", "clock", "metronome", "pendulum", "geiger", "blinker", "click"],
    "Electric_shaver_and_electric_razor": ["shaver", "razor", "clipper", "trimmer", "buzz", "motor"],
    "Goose": ["goose", "geese", "honk", "duck", "bird", "quack", "fowl"],
    "Firecracker": ["firecracker", "firework", "explosion", "bang", "pop", "gunshot", "pistol"],
    "Gears": ["gear", "ratchet", "clockwork", "mechanism", "machinery", "motor", "winch", "chain"],
    "Synthetic_singing": ["singing", "vocal", "synthesizer", "choir", "opera", "robot", "voice"],
    "Baby_laughter": ["baby", "laugh", "giggle", "chuckle", "child", "infant"],
    "Splinter": ["splinter", "crack", "wood", "snap", "branch", "twig", "break"],
    "Clip-clop": ["clip-clop", "horse", "hoof", "gallop", "trot", "clack", "tap"],
    "Helicopter": ["helicopter", "chopper", "rotor", "propeller", "airplane", "engine"],
    "Bee_and_wasp_and_etc.": ["bee", "wasp", "hornet", "bumblebee", "insect", "mosquito", "fly", "buzz"],
    "Growling": ["growl", "snarl", "dog", "lion", "tiger", "bear", "wolf", "cougar", "roar"],
    "Grunt": ["grunt", "groan", "pig", "boar", "throat", "effort"],
    "Lawn_mower": ["lawn mower", "mower", "chainsaw", "engine", "motor", "trimmer", "blower"],
    "Throat_clearing": ["throat", "cough", "sneeze", "grunt", "hem", "voice"],
    "Maraca": ["maraca", "shaker", "cabasa", "tambourine", "rattle", "rainstick"],
    "Pigeon_and_dove": ["pigeon", "dove", "coo", "bird", "wing", "flap"],
    "Police_car_(siren)": ["police", "siren", "ambulance", "fire truck", "alarm", "horn"],
    "Toothbrush": ["toothbrush", "brush", "scrub", "sweep", "bristle", "scrape"],
    "Buzzer": ["buzzer", "buzz", "alarm", "horn", "beep", "bell", "timer"],
    "Chop": ["chop", "axe", "hatchet", "wood", "hack", "split", "thwack"],
    "Trombone": ["trombone", "trumpet", "tuba", "horn", "brass", "bugle"],
    "Wail_and_moan": ["wail", "moan", "groan", "cry", "sob", "howl", "whimper", "siren"],
    "Thunk": ["thunk", "thump", "clunk", "knock", "bang", "thud", "slam"],
})


def run_synth_selection_for_llm(llm_tag, batch_size=130):
    t0 = time.time()
    cfg = LLM_CONFIGS[llm_tag]
    max_l = cfg["max_scan_layer"]
    layer_names = ["embed_tokens"] + [f"L{i}" for i in range(max_l - 1)]

    names_873, domains_873, X_da_873, Y_qwen_873 = load_873_clean_dasheng_and_qwen()
    esc_real = np.load(BASE / "esc" / "feats.npz", allow_pickle=True)
    esc_classes = [str(c) for c in esc_real["classes"]]
    fsd_eval = np.load(BASE / "beans_bridge" / "overnight_dec23" / "job2_second_dataset" / "fsd50k_eval_feats.npz", allow_pickle=True)
    fsd_eval_names = [str(c) for c in fsd_eval["prompt_names"]]
    locked_eval = json.loads((BASE / "beans_bridge" / "overnight_dec23" / "job2_second_dataset" / "fsd50k_groups_locked.json").read_text())
    locked_dev = json.loads((OUT / "fsd50k_dev_groups_locked.json").read_text())
    fsd_dev_names = [c["prompt_name"] for g in locked_dev["groups"] for c in g["classes"]]
    assert len(fsd_dev_names) == 100

    print(f"\n================ [Step 2] {llm_tag} ({cfg['repo']}) ================", flush=True)
    Path(cfg["cache_dir"]).mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(cfg["repo"], cache_dir=cfg["cache_dir"], local_files_only=cfg["local_only"])
    model = AutoModelForCausalLM.from_pretrained(
        cfg["repo"], dtype=torch.bfloat16, device_map="cuda", cache_dir=cfg["cache_dir"], local_files_only=cfg["local_only"]
    ).eval()
    inj = LLMInjector(model, tok, use_chat_template=cfg["use_chat_template"])
    parity = inj.verify_hook_parity()

    # Load or extract text reps (ZERO real audio!)
    if llm_tag == "qwen25_7b":
        Y_873 = Y_qwen_873  # (873, 16, 3584)
        # Also extract Qwen text reps for the 100 FSD50K-dev class names & build per-group 873 filter masks!
        qdev_p = OUT / "qwen_fsd50k_dev_reps.npz"
        if not qdev_p.exists():
            print("  [Text-Only] Extracting Qwen prompt_ctx reps for 100 FSD50K-dev class names...", flush=True)
            Y_qdev = inj.extract_prompt_ctx_reps(fsd_dev_names, max_l)  # (16, 100, 3584)
            np.savez_compressed(qdev_p, prompt_ctx=Y_qdev.astype(np.float16), prompt_names=np.array(fsd_dev_names))
        else:
            Y_qdev = np.asarray(np.load(qdev_p, allow_pickle=True)["prompt_ctx"], dtype=np.float64)
        Y_qdev_t = np.asarray(Y_qdev, dtype=np.float64).transpose(1, 0, 2)  # (100, 16, 3584)

        # Build & save strict per-group 873-concept exclusion masks for FSD50K-eval (9 groups) & FSD50K-dev (10 groups)
        qfsd_eval = np.load(BASE / "beans_bridge" / "overnight_dec23" / "job2_second_dataset" / "qwen_fsd50k_reps.npz", allow_pickle=True)
        Y_qeval_t = np.asarray(qfsd_eval["prompt_ctx"], dtype=np.float64)[:16].transpose(1, 0, 2)

        eval_masks = []
        for g in locked_eval["groups"]:
            gid = g["group_id"]
            raws = [c["raw_label"] for c in g["classes"]]
            pns = [c["prompt_name"] for c in g["classes"]]
            m = filter_873_for_group(names_873, Y_qwen_873, raws, pns, Y_qeval_t[gid * 10 : (gid + 1) * 10], EXTRA_SYNONYMS)
            m["group_id"] = gid
            eval_masks.append(m)
        (OUT / "fsd50k_eval_873_masks.json").write_text(json.dumps(eval_masks, indent=2))
        print(f"  Saved fsd50k_eval_873_masks.json: kept counts = {[m['n_kept'] for m in eval_masks]}", flush=True)

        dev_masks = []
        for g in locked_dev["groups"]:
            gid = g["group_id"]
            raws = [c["raw_label"] for c in g["classes"]]
            pns = [c["prompt_name"] for c in g["classes"]]
            m = filter_873_for_group(names_873, Y_qwen_873, raws, pns, Y_qdev_t[gid * 10 : (gid + 1) * 10], DEV_EXTRA_SYNONYMS)
            m["group_id"] = gid
            dev_masks.append(m)
        (OUT / "fsd50k_dev_873_masks.json").write_text(json.dumps(dev_masks, indent=2))
        print(f"  Saved fsd50k_dev_873_masks.json: kept counts = {[m['n_kept'] for m in dev_masks]}", flush=True)
    else:
        reps_p = OUT / f"{llm_tag}_all_text_reps.npz"
        if not reps_p.exists():
            print(f"  [Text-Only] Extracting {llm_tag} prompt_ctx reps ({max_l} layers) for 873 synth + 50 ESC + 90 FSD-eval + 100 FSD-dev...", flush=True)
            t_ex = time.time()
            Y_873 = inj.extract_prompt_ctx_reps(names_873, max_l).transpose(1, 0, 2).astype(np.float64)
            Y_esc = inj.extract_prompt_ctx_reps(esc_classes, max_l).transpose(1, 0, 2).astype(np.float64)
            Y_fev = inj.extract_prompt_ctx_reps(fsd_eval_names, max_l).transpose(1, 0, 2).astype(np.float64)
            Y_fdv = inj.extract_prompt_ctx_reps(fsd_dev_names, max_l).transpose(1, 0, 2).astype(np.float64)
            np.savez_compressed(
                reps_p,
                Y_873=Y_873.astype(np.float16),
                Y_esc=Y_esc.astype(np.float16),
                Y_fsd_eval=Y_fev.astype(np.float16),
                Y_fsd_dev=Y_fdv.astype(np.float16),
            )
            print(f"  Saved {reps_p} in {time.time()-t_ex:.1f}s", flush=True)
        else:
            z = np.load(reps_p, allow_pickle=True)
            Y_873 = np.asarray(z["Y_873"], dtype=np.float64)

    # ------------------------------------------------------------------
    # 1. FIXED ALL-10-ROTATION SYNTHETIC ORACLE LAYER SCAN (20 concepts = 2 groups x 10 rots)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(SEED)
    perm_873 = rng.permutation(873)
    ora_groups = [perm_873[0:10], perm_873[10:20]]
    null_cache = {}
    oracle_by_layer = {}
    print(f"  [1/3] Running FIXED all-10-rotation synthetic Oracle scan across {max_l} layers (20 concepts x 10 rots)...", flush=True)
    for li, lname in enumerate(layer_names):
        hook_l = -1 if li == 0 else (li - 1)
        raw_accs, cal_accs = [], []
        for gidx in ora_groups:
            opt_names = [names_873[i] for i in gidx]
            res = eval_10way_all_rotations(
                inj.score_10way, inj.build_10way_prompt, opt_names, Y_873[gidx, li, :], np.arange(10), hook_l, batch_size=20, null_cache=null_cache
            )
            raw_accs.append(res["mean_raw_acc"])
            cal_accs.append(res["mean_cal_acc"])
        r_m = float(np.mean(raw_accs))
        c_m = float(np.mean(cal_accs))
        oracle_by_layer[lname] = {"li": li, "hook_l": hook_l, "raw": r_m, "cal": c_m}
        print(f"    Oracle {lname:12s}: raw={r_m*100:5.1f}% | cal={c_m*100:5.1f}%", flush=True)

    readable_li = [li for li, ln in enumerate(layer_names) if oracle_by_layer[ln]["cal"] >= 0.80]
    readable_names = [layer_names[li] for li in readable_li]
    print(f"  Readable layers (Oracle cal >= 80%): {readable_names} ({len(readable_li)} layers)", flush=True)
    # Always include embed_tokens (li=0) in the search so input-layer settings are selected by the exact same search!
    sweep_li = sorted(set(readable_li) | {0})

    # ------------------------------------------------------------------
    # 2. 5-FOLD SYNTHETIC SPLIT (200 held-out synthetic concepts = 20 disjoint 10-way groups!)
    # ------------------------------------------------------------------
    folds = np.array_split(perm_873, 5)
    # Take 4 disjoint 10-way groups per fold = 40 held-out concepts/fold x 5 folds = 200 held-out concepts!
    val_groups_by_fold = []
    for f in range(5):
        vf = folds[f]
        grps_f = [vf[g * 10 : (g + 1) * 10] for g in range(4)]
        val_groups_by_fold.append(grps_f)
    all_val_ids = np.concatenate([g for fg in val_groups_by_fold for g in fg])
    assert len(all_val_ids) == 200 and len(set(all_val_ids.tolist())) == 200

    # CPU 5-fold synthetic CV on the EXACT same 200 held-out concepts (20 groups) to select Ridge lambda* per layer
    print(f"  [2/3] Synthetic CPU 5-fold CV on 200 held-out concepts (selecting Ridge lambda* per swept layer)...", flush=True)
    cpu_cv = {}
    for li in sweep_li:
        lname = layer_names[li]
        Y_L = Y_873[:, li, :]

        # Procrustes CPU CV
        proc_hits = []
        for f in range(5):
            tr = np.concatenate([folds[j] for j in range(5) if j != f])
            fit_p = fit_map(X_da_873[tr], Y_L[tr], "procrustes")
            for gidx in val_groups_by_fold[f]:
                sc = cpu_cosine_scores(X_da_873[gidx] - fit_p["mu_x"], fit_p, Y_L[gidx])
                proc_hits.extend(tie_aware_hits(sc, np.arange(10)).tolist())
        proc_acc = float(np.mean(proc_hits))

        # Ridge CPU CV over lambda grid
        lam_scores = {}
        best_lam, best_r_acc = None, -1.0
        for lam in RIDGE_LAMBDAS:
            r_hits = []
            for f in range(5):
                tr = np.concatenate([folds[j] for j in range(5) if j != f])
                fit_r = fit_map(X_da_873[tr], Y_L[tr], "ridge", lam=lam)
                for gidx in val_groups_by_fold[f]:
                    sc = cpu_cosine_scores(X_da_873[gidx] - fit_r["mu_x"], fit_r, Y_L[gidx])
                    r_hits.extend(tie_aware_hits(sc, np.arange(10)).tolist())
            acc = float(np.mean(r_hits))
            lam_scores[str(lam)] = acc
            if acc > best_r_acc:
                best_r_acc, best_lam = acc, lam

        cpu_cv[lname] = {
            "procrustes_cpu_200": proc_acc,
            "ridge_best_lam": best_lam,
            "ridge_cpu_200": best_r_acc,
            "ridge_lam_curve": lam_scores,
        }
        print(f"    CPU-CV {lname:12s}: Procrustes={proc_acc*100:5.2f}% | Ridge(lam={best_lam:5g})={best_r_acc*100:5.2f}%", flush=True)

    # ------------------------------------------------------------------
    # 3. FULL GPU SYNTHETIC SELECTION: ALL readable layers x {Procrustes, Ridge(lam*)} x ALL 13 recipes
    #    on 200 held-out synthetic concepts x ALL 10 rotations (= 2,000 queries per cell!)
    # ------------------------------------------------------------------
    cand_specs = []
    for meth in ["procrustes", "ridge"]:
        for rec in ALL_RECIPES:
            cand_specs.append((meth, rec))
    M_cands = len(cand_specs)  # 26 candidates batched together per prompt!
    print(f"\n  [3/3] Full GPU synthetic selection: {len(sweep_li)} layers (embed + {len([x for x in readable_li if x > 0])} readable hidden) x {M_cands} (method, recipe) = {len(sweep_li)*M_cands} cells", flush=True)
    print(f"        Each cell scored on 200 held-out synthetic concepts x ALL 10 rotations (2,000 queries)...", flush=True)

    grid_results = {}
    best_mid = None
    best_mid_key = (-1.0, -1.0, -999)
    best_emb = None
    best_emb_key = (-1.0, -1.0)

    for li in sweep_li:
        t_l = time.time()
        lname = layer_names[li]
        hook_l = -1 if li == 0 else (li - 1)
        Y_L = Y_873[:, li, :]
        lam_star = float(cpu_cv[lname]["ridge_best_lam"])

        raw_item_scores = [[] for _ in range(M_cands)]
        cal_item_scores = [[] for _ in range(M_cands)]

        for f in range(5):
            tr = np.concatenate([folds[j] for j in range(5) if j != f])
            fit_p = fit_map(X_da_873[tr], Y_L[tr], "procrustes")
            fit_r = fit_map(X_da_873[tr], Y_L[tr], "ridge", lam=lam_star)

            for gidx in val_groups_by_fold[f]:
                opt_names = [names_873[i] for i in gidx]
                Xc_p = X_da_873[gidx] - fit_p["mu_x"]
                Xc_r = X_da_873[gidx] - fit_r["mu_x"]
                vecs_list = []
                for meth, rec in cand_specs:
                    if meth == "procrustes":
                        vecs_list.append(project_for_injection(Xc_p, fit_p, rec))
                    else:
                        vecs_list.append(project_for_injection(Xc_r, fit_r, rec))

                res_m = eval_10way_all_rotations_multi(
                    inj.score_10way, inj.build_10way_prompt, opt_names, vecs_list, np.arange(10), hook_l,
                    batch_size=batch_size, null_cache=null_cache,
                )
                for m_i in range(M_cands):
                    raw_item_scores[m_i].extend(res_m[m_i]["item_raw_acc"].tolist())
                    cal_item_scores[m_i].extend(res_m[m_i]["item_cal_acc"].tolist())

        # Summarize all 26 cells at this layer
        layer_best_cal = -1.0
        layer_best_desc = ""
        for m_i, (meth, rec) in enumerate(cand_specs):
            r_arr = np.array(raw_item_scores[m_i], dtype=np.float64)
            c_arr = np.array(cal_item_scores[m_i], dtype=np.float64)
            assert len(c_arr) == 200
            rm, rse, rci = bootstrap_ci(r_arr)
            cm, cse, cci = bootstrap_ci(c_arr)
            cell_key = f"{lname}__{meth}__{rec}"
            cell_obj = {
                "layer": lname,
                "li": li,
                "hook_l": hook_l,
                "method": meth,
                "lam": None if meth == "procrustes" else lam_star,
                "recipe": rec,
                "n_heldout_concepts": 200,
                "n_rotations_per_concept": 10,
                "synth_raw": rm,
                "synth_raw_ci95": rci,
                "synth_cal": cm,
                "synth_cal_ci95": cci,
                "cpu_cv_200": cpu_cv[lname]["procrustes_cpu_200"] if meth == "procrustes" else cpu_cv[lname]["ridge_cpu_200"],
            }
            grid_results[cell_key] = cell_obj
            if cm > layer_best_cal:
                layer_best_cal = cm
                layer_best_desc = f"{meth} + {rec} (cal={cm*100:.2f}%, raw={rm*100:.2f}%)"

            if li == 0:
                k_e = (cm, rm)
                if k_e > best_emb_key:
                    best_emb_key = k_e
                    best_emb = cell_obj
            else:
                k_m = (cm, rm, -li)
                if k_m > best_mid_key:
                    best_mid_key = k_m
                    best_mid = cell_obj

        # Also log best Procrustes vs best Ridge at this layer
        bp_l = max((v for k, v in grid_results.items() if v["li"] == li and v["method"] == "procrustes"), key=lambda x: (x["synth_cal"], x["synth_raw"]))
        br_l = max((v for k, v in grid_results.items() if v["li"] == li and v["method"] == "ridge"), key=lambda x: (x["synth_cal"], x["synth_raw"]))
        print(
            f"    {lname:12s} ({time.time()-t_l:4.1f}s) | best Proc: {bp_l['recipe']:16s} cal={bp_l['synth_cal']*100:5.2f}% raw={bp_l['synth_raw']*100:5.2f}% | "
            f"best Ridge(l={lam_star:g}): {br_l['recipe']:16s} cal={br_l['synth_cal']*100:5.2f}% raw={br_l['synth_raw']*100:5.2f}%",
            flush=True,
        )

    print(f"\n  >>> [{llm_tag}] LOCKED MID-LAYER:   {best_mid['layer']} | {best_mid['method']} (lam={best_mid['lam']}) | {best_mid['recipe']} | synth cal={best_mid['synth_cal']*100:.2f}% raw={best_mid['synth_raw']*100:.2f}%", flush=True)
    print(f"  >>> [{llm_tag}] LOCKED INPUT-LAYER: embed_tokens | {best_emb['method']} (lam={best_emb['lam']}) | {best_emb['recipe']} | synth cal={best_emb['synth_cal']*100:.2f}% raw={best_emb['synth_raw']*100:.2f}%", flush=True)

    # Top-10 overall mid-layer cells and top-5 embed cells for transparent reporting
    top10_mid = sorted([v for v in grid_results.values() if v["li"] > 0], key=lambda x: (-x["synth_cal"], -x["synth_raw"]))[:10]
    top5_emb = sorted([v for v in grid_results.values() if v["li"] == 0], key=lambda x: (-x["synth_cal"], -x["synth_raw"]))[:5]
    best_mid_proc = max([v for v in grid_results.values() if v["li"] > 0 and v["method"] == "procrustes"], key=lambda x: (x["synth_cal"], x["synth_raw"]))
    best_mid_ridge = max([v for v in grid_results.values() if v["li"] > 0 and v["method"] == "ridge"], key=lambda x: (x["synth_cal"], x["synth_raw"]))

    out_obj = {
        "llm": llm_tag,
        "repo": cfg["repo"],
        "parity": parity,
        "n_clean_concepts": 873,
        "n_heldout_concepts": 200,
        "n_rotations_per_concept": 10,
        "oracle_by_layer": oracle_by_layer,
        "readable_layers": readable_names,
        "cpu_cv_by_layer": cpu_cv,
        "locked_mid": best_mid,
        "locked_input": best_emb,
        "best_mid_procrustes": best_mid_proc,
        "best_mid_ridge": best_mid_ridge,
        "top10_mid_cells": top10_mid,
        "top5_input_cells": top5_emb,
        "full_grid": grid_results,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT / f"step2_selection_{llm_tag}.json").write_text(json.dumps(out_obj, indent=2))
    print(f"  Saved step2_selection_{llm_tag}.json in {out_obj['elapsed_sec']}s", flush=True)

    del model, tok, inj
    gc.collect()
    torch.cuda.empty_cache()
    return out_obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True, choices=["qwen25_7b", "llama31_8b"])
    ap.add_argument("--batch-size", type=int, default=130)
    args = ap.parse_args()
    run_synth_selection_for_llm(args.llm, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
