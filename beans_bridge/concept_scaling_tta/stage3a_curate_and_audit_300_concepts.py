"""Stage 3A (GPU Qwen Audit — uses cached Qwen2.5-7B-Instruct offline):
Curates ~370 concrete, audible non-ESC-50 sound concepts across 7 domains, runs a STRICT TWO-LAYER
EXCLUSION AUDIT (Zero ESC-50 Leakage!):
  - Layer 1: Programmatic lexical / stem / synonym / category-twin blocklist removing any candidate
             overlapping ANY of the 50 ESC-50 classes.
  - Layer 2: Qwen2.5-7B-Instruct prompt_ctx (Emb..L14) semantic cosine audit against all 50 ESC-50 classes
             at BOTH L8 and embed_tokens (centered by ESC-50 mean), dropping the highest-cosine overlapping
             candidates so EXACTLY 300 cleanest non-overlapping concepts remain!
Saves:
  - concepts_300_audited.json (all 300 concepts with domain, nearest ESC-50 class, L8 & embed cosine, plus dropped audit log)
  - qwen_300concepts_reps.npz (prompt_ctx [16, 300, 3584] for Emb..L14, layer_names, concepts, domains)
"""
import os
import re
import time
from pathlib import Path

BASE_DIR = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
OUT_DIR = BASE_DIR / "beans_bridge" / "concept_scaling_tta"
QWEN_CACHE = BASE_DIR / "beans_bridge" / "icl_alignment" / "_hf_cache"

os.environ["HF_HOME"] = str(QWEN_CACHE)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common_scaling import (
    READABLE_INDICES,
    l2_norm,
    load_esc50,
    load_esc_qwen_reps,
    save_json,
)

MODEL_REPO = "Qwen/Qwen2.5-7B-Instruct"
TARGET_N = 300

# Strict Layer-1 Lexical / Stem / Synonym / Category-Twin Blocklist covering ALL 50 ESC-50 classes!
# Matched case-insensitively on word stems / tokens.
BLOCKLIST_PATTERNS = [
    # 0-9 Animals: dog, rooster, pig, cow, frog, cat, hen, insects, sheep, crow
    r"\bdogs?\b", r"\bbark", r"\bpupp", r"\bcat\b", r"\bcats\b", r"\bmeow", r"\bpurr",
    r"\brooster", r"\bhen\b", r"\bhens\b", r"\bchicken", r"\bpig\b", r"\bpigs\b", r"\boink",
    r"\bcow\b", r"\bcows\b", r"\bmoo\b", r"\bmooing", r"\bcattle", r"\bfrog", r"\btoad", r"\bcroak",
    r"\bsheep", r"\blamb", r"\bbleat", r"\bgoat", r"\bcrow\b", r"\bcrows\b", r"\braven",
    r"\binsect", r"\bbee\b", r"\bbees\b", r"\bwasp", r"\bmosquito", r"\bfly\b", r"\bflies\b",
    r"\bcricket", r"\bcicada", r"\bgrasshopper", r"\bbird", r"\bchirp", r"\btweet", r"\bsongbird",
    # 10-19 Natural/Water: rain, sea waves, crackling fire, crickets, chirping birds, water drops, wind, pouring water, toilet flush, thunderstorm
    r"\brain", r"\bdrizzle", r"\bshower", r"\bhail", r"\bwave", r"\bsurf\b", r"\bocean", r"\bsea\b",
    r"\bfire\b", r"\bfires\b", r"\bflame", r"\bcampfire", r"\bbonfire", r"\bcrackl",
    r"\bwater", r"\bdrop", r"\bdrip", r"\bpour", r"\bsplash", r"\bbrook", r"\bwaterfall",
    r"\bwind\b", r"\bwinds\b", r"\bbreeze", r"\bgale\b", r"\btoilet", r"\bflush",
    r"\bthunder", r"\bstorm",
    # 20-29 Human non-speech: crying baby, sneezing, clapping, breathing, coughing, footsteps, laughing, brushing teeth, snoring, drinking sipping
    r"\bbaby", r"\bbabies", r"\binfant", r"\bcry", r"\bsob", r"\bsneez",
    r"\bclap", r"\bapplaus", r"\bbreath", r"\bpant", r"\bsigh", r"\bcough",
    r"\bfootstep", r"\bwalk", r"\bstomp", r"\bmarch", r"\blaugh", r"\bgiggl", r"\bchuckl",
    r"\bbrush", r"\btoothbrush", r"\bsnor", r"\bdrink", r"\bsip", r"\bgulp", r"\bslurp",
    # 30-39 Interior/Domestic: door wood knock, mouse click, keyboard typing, door wood creaks, can opening, washing machine, vacuum cleaner, clock alarm, clock tick, glass breaking
    r"\bknock", r"\bdoor", r"\bmouse", r"\bclick", r"\bkeyboard", r"\btype\b", r"\btyping", r"\btypewriter",
    r"\bcreak", r"\bsqueak", r"\bcan\b", r"\bcans\b", r"\bpop\b", r"\bpopping", r"\bsoda",
    r"\bwash", r"\blaundry", r"\bdryer", r"\bvacuum", r"\bhoover",
    r"\bclock", r"\balarm", r"\btick", r"\bglass", r"\bshatter",
    # 40-49 Exterior/Urban: helicopter, chainsaw, siren, car horn, engine, train, church bells, airplane, fireworks, hand saw
    r"\bhelicopter", r"\bchopper", r"\bchainsaw", r"\bsaw\b", r"\bsawing",
    r"\bsiren", r"\bambulance", r"\bpolice", r"\bhorn\b", r"\bhorns\b", r"\bhonk",
    r"\bengine", r"\bmotor", r"\brev\b", r"\brevving", r"\btrain\b", r"\btrains\b",
    r"\blocomotive", r"\bsubway", r"\brail", r"\bbell\b", r"\bbells\b", r"\bchime", r"\bchurch",
    r"\bairplane", r"\bjet\b", r"\bplane\b", r"\bfirework", r"\bfirecracker", r"\bexplosion", r"\bexplod",
]

# ~380 diverse, concrete, audible candidate sound concepts across 7 domains
CANDIDATE_CONCEPTS_BY_DOMAIN = {
    "wildlife": [
        "wolf howling",
        "lion roaring",
        "elephant trumpeting",
        "horse galloping",
        "horse neighing",
        "duck quacking",
        "owl hooting",
        "seagull squawking",
        "dolphin whistling",
        "whale singing",
        "rattlesnake rattling",
        "woodpecker drumming",
        "donkey braying",
        "chimpanzee chattering",
        "sea lion bellowing",
        "bear growling",
        "tiger snarling",
        "monkey screeching",
        "parrot squawking",
        "pigeon cooing",
        "goose cackling",
        "turkey gobbling",
        "peacock calling",
        "elk bugling",
        "hyena cackling",
        "coyote yipping",
        "fox yelping",
        "walrus bellowing",
        "hippo grunting",
        "camel groaning",
        "alligator hissing",
        "cobra hissing",
        "eagle screeching",
        "hawk shrieking",
        "loon wailing",
        "penguin braying",
        "bat sonar squealing",
        "squirrel chattering",
        "raccoon chittering",
        "baboon grunting",
        "gorilla chest beating",
        "gibbon whooping",
        "cougar screaming",
        "leopard growling",
        "deer snorting",
        "buffalo snorting",
        "wild boar grunting",
        "alpaca humming",
        "guinea pig wheeking",
        "ostrich booming",
        "macaw squawking",
        "magpie chattering",
        "kookaburra calling",
        "flamingo honking",  # will be caught by Layer 1!
        "flamingo squawking",
        "moose bellowing",
        "panther snarling",
        "badger hissing",
        "otter squealing",
        "ferret dooking",
    ],
    "nature_earth": [
        "ice cracking",
        "avalanche rumbling",
        "earthquake tremor",
        "volcano erupting",
        "leaves rustling",
        "geyser hissing",
        "glacier calving",
        "rockslide tumbling",
        "gravel crunching",
        "snow crunching",
        "twigs snapping",
        "tree branch snapping",
        "bamboo clacking",
        "mud bubbling",
        "cave echoing",
        "pebbles rattling",
        "sand sliding",
        "dry grass rustling",
        "tree trunk groaning",
        "pine cones falling",
        "boulder rolling",
        "lava bubbling",
        "steam venting",
        "ice cubes clinking",
        "creek babbling",
        "river rapids",
        "hot spring bubbling",
        "cornfield rustling",
        "canyon echoing",
        "geothermal vent hissing",
        "stalactite ringing",
        "frozen lake booming",
        "sandstone crumbling",
        "kelp rattling",
    ],
    "human_vocal_body": [
        "whistling a tune",
        "whispering",
        "humming a melody",
        "yawning",
        "hiccuping",
        "snapping fingers",
        "throat clearing",
        "screaming",
        "cheering crowd",
        "booing crowd",
        "murmuring crowd",
        "burping",
        "chewing crunchy food",
        "kissing sound",
        "knuckle cracking",
        "opera singing",
        "choir chanting",
        "beatboxing",
        "yodeling",
        "tongue trilling",
        "lip smacking",
        "slapping palm",
        "rubbing hands together",
        "scratching fabric",
        "shushing",
        "gargling",
        "groaning",
        "gasping",
        "grunting",
        "whimpering",
        "crowd chanting",
        "blowing nose",
        "blowing soap bubbles",
        "stadium crowd roaring",
        "audience murmuring",
        "chattering teeth",
        "finger tapping desk",
        "gavel banging",
        "referee whistle",
        "coach whistle",
        "human whistling shrill",
        "throat singing",
        "rap vocal rhythm",
        "humming choir",
        "snapping wet towel",
    ],
    "musical_instruments": [
        "acoustic guitar strumming",
        "electric guitar riff",
        "piano chord",
        "grand piano arpeggio",
        "violin bowing",
        "cello playing",
        "double bass plucking",
        "viola playing",
        "harp arpeggio",
        "banjo picking",
        "mandolin tremolo",
        "ukulele strumming",
        "sitar resonance",
        "lute plucking",
        "harpsichord playing",
        "trumpet fanfare",
        "trombone slide",
        "brass bugle call",
        "tuba bass note",
        "cornet solo",
        "saxophone solo",
        "clarinet melody",
        "oboe reed note",
        "bassoon playing",
        "flute melody",
        "piccolo trill",
        "pan flute",
        "recorder flute playing",
        "harmonica blues",
        "accordion bellows",
        "bagpipes droning",
        "pipe organ chord",
        "snare drum roll",
        "bass drum thump",
        "tom drum fill",
        "timpani roll",
        "bongo drums",
        "conga drums",
        "djembe drumming",
        "tabla rhythm",
        "taiko drum strike",
        "cymbal crash",
        "hi-hat rhythmic",
        "tambourine shaking",
        "maracas shaking",
        "castanets clacking",
        "triangle ringing",
        "gong strike",
        "xylophone melody",
        "marimba chord",
        "vibraphone resonance",
        "glockenspiel notes",
        "steel drum melody",
        "kalimba plucking",
        "didgeridoo drone",
        "theremin tone",
        "synthesizer pad",
        "electric organ riff",
        "jaw harp twang",
        "kazoo buzzing",
        "ocarina melody",
        "dulcimer strumming",
        "zither plucking",
        "shamisen plucking",
        "erhu bowing",
        "balalaika strumming",
        "hurdy gurdy drone",
        "celesta notes",
        "woodblock tapping",
        "claves striking",
        "guiro scraping",
        "cabasa shaking",
        "vibraslap rattling",
        "cajon drumming",
        "tuning fork hum",
        "metronome beat",
        "music box melody",
        "bass guitar groove",
    ],
    "household_office": [
        "frying pan sizzling",
        "tea kettle whistling",
        "blender whirring",
        "microwave beeping",
        "toaster springing",
        "coffee grinder",
        "espresso machine steaming",
        "zipper pulling",
        "velcro ripping",
        "scissors snipping",
        "paper tearing",
        "paper crumpling",
        "book pages flipping",
        "stapler punching",
        "coin spinning",
        "keys jingling",
        "corkscrew pulling",
        "wine cork uncorking",
        "dishes clattering",
        "silverware rattling",
        "knife chopping vegetables",
        "egg whisking",
        "spray bottle spritzing",
        "adhesive tape ripping",
        "drawer sliding",
        "window blinds rattling",
        "light switch flipping",
        "hair blower",
        "electric shaver buzzing",
        "sewing machine stitching",
        "lawn mower",
        "leaf blower",
        "pressure cooker hissing",
        "telephone ringing",
        "rotary phone dialing",
        "fax modem screeching",
        "camera shutter snapping",
        "cash register drawer",
        "slot machine spinning",
        "chalk writing on blackboard",
        "pencil scribbling",
        "marker drawing on paper",
        "eraser rubbing paper",
        "hole puncher",
        "paper shredder",
        "printer feeding paper",
        "copier scanning",
        "umbrella opening",
        "matchstick striking",
        "lighter flicking",
        "aerosol spray mist",
        "balloon inflating",
        "bubble wrap snapping",
        "cardboard box folding",
        "aluminum foil crinkling",
        "plastic bag rustling",
        "ceramic marble rolling",
        "dice shaking in cup",
        "poker chips clinking",
        "shuffling playing cards",
        "dominoes toppling",
        "pendulum swinging",
        "padlock latching",
        "suitcase rolling",
        "shopping cart rolling",
        "mortar and pestle grinding",
        "pepper mill grinding",
        "cheese grater scraping",
        "rolling pin thumping",
        "ice crusher",
        "garlic press",
        "pot lid rattling",
        "soup boiling",
        "bacon frying",
        "corn kernels bursting",
        "oven timer dinging",
        "wooden spoon stirring",
        "tin foil tearing",
        "velvet curtain drawing",
    ],
    "sports_games": [
        "bowling pins crashing",
        "basketball bouncing",
        "tennis racket hitting ball",
        "ping pong rally",
        "billiard balls clacking",
        "golf club swinging",
        "baseball bat crack",
        "hockey puck slap",
        "skateboard rolling",
        "roller skates gliding",
        "ice skates carving",
        "skiing on snow",
        "archery bow twang",
        "arrow hitting target",
        "boxing glove punch",
        "jump rope whipping",
        "fencing swords clashing",
        "dart hitting dartboard",
        "foosball rods sliding",
        "pinball flippers",
        "arcade joystick",
        "starting pistol",
        "gym weights clanking",
        "treadmill belt",
        "rowing machine",
        "bicycle chain pedaling",
        "bicycle spokes spinning",
        "trampoline springing",
        "volleyball spike",
        "soccer ball kick",
        "badminton shuttlecock",
        "squash ball bounce",
        "air hockey puck",
        "curling stone sliding",
        "pool cue striking",
    ],
    "tools_industrial_urban": [
        "jackhammer pounding",
        "power drill whirring",
        "nail gun firing",
        "hammer pounding nail",
        "wrench ratcheting",
        "metal welding hissing",
        "anvil clanging",
        "sandblaster hissing",
        "forklift reversing beep",
        "crane winch winding",
        "conveyor belt humming",
        "printing press clanking",
        "factory steam release",
        "air compressor pumping",
        "hydraulic press",
        "lathe turning metal",
        "angle grinder sparks",
        "chisel striking stone",
        "file rasping metal",
        "sandpaper rubbing wood",
        "wood planer shaving",
        "paint roller rolling",
        "crowbar prying",
        "bolt cutter snapping",
        "staple gun",
        "rivet gun",
        "sledgehammer strike",
        "axe chopping wood",
        "pickaxe striking rock",
        "shovel digging dirt",
        "rake scraping gravel",
        "wheelbarrow rolling",
        "tire screeching",
        "windshield wipers swishing",
        "turn signal blinker",
        "seatbelt buckling",
        "parking brake ratcheting",
        "air brake hissing",
        "boat hull slapping",
        "oar paddling",
        "anchor chain rattling",
        "ship fog signal",
        "steam whistle",
        "elevator ding",
        "escalator humming",
        "crosswalk beeping",
        "turnstile clunking",
        "vending machine dispensing",
        "coin acceptor clinking",
        "gate latch clanking",
        "metal chain rattling",
        "rope pulley hoisting",
        "garage shutter rolling",
        "geiger counter",
        "sonar ping",
        "morse code beeping",
        "radio static tuning",
        "walkie talkie squelch",
        "telephone dial tone",
        "busy phone signal",
    ],
}


def layer1_filter(candidates_by_domain, esc_classes):
    compiled = [re.compile(pat, flags=re.IGNORECASE) for pat in BLOCKLIST_PATTERNS]
    # Also dynamically add every ESC-50 exact word token (length >= 3)
    esc_words = set()
    for c in esc_classes:
        for w in c.lower().split():
            if len(w) >= 3:
                esc_words.add(w)

    seen_norm = set()
    kept = []
    dropped = []
    for dom, items in candidates_by_domain.items():
        for raw in items:
            name = raw.strip().lower()
            if name in seen_norm:
                continue
            seen_norm.add(name)
            hit_pat = None
            for pat, rgx in zip(BLOCKLIST_PATTERNS, compiled):
                if rgx.search(name):
                    hit_pat = pat
                    break
            if hit_pat is None:
                toks = re.findall(r"[a-z]+", name)
                for w in toks:
                    if w in esc_words:
                        hit_pat = f"esc_word:{w}"
                        break
            if hit_pat is not None:
                dropped.append(dict(concept=name, domain=dom, reason=hit_pat))
            else:
                kept.append(dict(concept=name, domain=dom))
    return kept, dropped


@torch.inference_mode()
def extract_qwen_readable_reps(model, tok, concepts):
    """Extract prompt_ctx Emb..L14 (16 layers) identically to phase1_extract_and_oracle.py."""
    E_weight = model.get_input_embeddings().weight.detach().float().cpu().numpy()
    prompt_prefix = "You hear a single sound:"
    p_pref_ids = tok.encode(prompt_prefix, add_special_tokens=False)

    n_read = len(READABLE_INDICES)  # 16: embed_tokens + L0..L14
    d_model = model.config.hidden_size
    reps = np.zeros((n_read, len(concepts), d_model), dtype=np.float32)

    for ci, cname in enumerate(concepts):
        p_full = tok.encode(f"{prompt_prefix} {cname}", add_special_tokens=False)
        assert p_full[: len(p_pref_ids)] == p_pref_ids, f"Prefix mismatch for {cname}"
        p_cname_ids = p_full[len(p_pref_ids) :]
        reps[0, ci] = E_weight[p_cname_ids].mean(axis=0)
        inp = torch.tensor([p_full], dtype=torch.long, device=model.device)
        out = model(input_ids=inp, output_hidden_states=True, use_cache=False)
        for l in range(n_read - 1):  # L0..L14 -> hidden_states[1..15]
            reps[l + 1, ci] = out.hidden_states[l + 1][0, -1, :].float().cpu().numpy()
    return reps


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _, _, _, _, esc_classes = load_esc50()
    esc_reps_29, _, layer_names = load_esc_qwen_reps()
    read_layer_names = [layer_names[i] for i in READABLE_INDICES]

    # Layer 1: Lexical / Stem / Synonym Exclusion
    kept_l1, dropped_l1 = layer1_filter(CANDIDATE_CONCEPTS_BY_DOMAIN, esc_classes)
    print(
        f"[Layer 1 Audit] Total unique candidates={len(kept_l1)+len(dropped_l1)} | "
        f"Passed Layer 1={len(kept_l1)} | Dropped by blocklist={len(dropped_l1)}",
        flush=True,
    )
    assert len(kept_l1) >= TARGET_N + 25, f"Need >= {TARGET_N + 25} Layer-1 survivors, got {len(kept_l1)}!"

    # Layer 2: Qwen2.5-7B-Instruct Semantic Cosine Audit
    print(f"[Layer 2 Audit] Loading cached {MODEL_REPO} in bfloat16 (offline)...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_REPO)
    model = AutoModelForCausalLM.from_pretrained(MODEL_REPO, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    cand_names = [x["concept"] for x in kept_l1]
    cand_reps_16 = extract_qwen_readable_reps(model, tok, cand_names)
    del model
    torch.cuda.empty_cache()

    # Compute centered cosine similarity against all 50 ESC-50 classes at L8 (index 9) AND embed_tokens (index 0)
    idx_L8 = read_layer_names.index("L8")
    idx_emb = 0

    def compute_max_cos(esc_mat, cand_mat):
        esc_u = l2_norm(esc_mat.astype(np.float64))
        cand_u = l2_norm(cand_mat.astype(np.float64))
        mu_esc = esc_u.mean(axis=0, keepdims=True)
        esc_c = l2_norm(esc_u - mu_esc)
        cand_c = l2_norm(cand_u - mu_esc)
        cos = cand_c @ esc_c.T  # (N_cand, 50)
        best_idx = np.argmax(cos, axis=1)
        best_val = cos[np.arange(len(cand_mat)), best_idx]
        return best_val, best_idx

    max_cos_L8, nn_L8 = compute_max_cos(esc_reps_29[idx_L8], cand_reps_16[idx_L8])
    max_cos_emb, nn_emb = compute_max_cos(esc_reps_29[idx_emb], cand_reps_16[idx_emb])

    # Audit score: max(max_cos_L8, max_cos_emb) -> drop the highest-overlapping candidates to leave exactly 300!
    scored = []
    for i, item in enumerate(kept_l1):
        audit_sc = float(max(max_cos_L8[i], max_cos_emb[i]))
        scored.append(
            dict(
                orig_idx=i,
                concept=item["concept"],
                domain=item["domain"],
                max_cos_L8=float(max_cos_L8[i]),
                nearest_esc_L8=esc_classes[int(nn_L8[i])],
                max_cos_emb=float(max_cos_emb[i]),
                nearest_esc_emb=esc_classes[int(nn_emb[i])],
                audit_max_cos=audit_sc,
            )
        )

    scored_sorted = sorted(scored, key=lambda x: x["audit_max_cos"])
    selected_300 = scored_sorted[:TARGET_N]
    dropped_l2 = scored_sorted[TARGET_N:]

    # Sort selected_300 deterministically by (domain, concept) for clean indexing
    selected_300 = sorted(selected_300, key=lambda x: (x["domain"], x["concept"]))
    sel_orig_idx = [x["orig_idx"] for x in selected_300]
    reps_300 = cand_reps_16[:, sel_orig_idx, :]  # (16, 300, 3584)

    # Clean up orig_idx from JSON and assign concept_id 0..299
    domain_counts = {}
    for cid, x in enumerate(selected_300):
        x.pop("orig_idx")
        x["concept_id"] = cid
        domain_counts[x["domain"]] = domain_counts.get(x["domain"], 0) + 1
    for x in dropped_l2:
        x.pop("orig_idx")

    # Compute ESC-50 internal nearest-neighbor cosine distribution for reference!
    esc_L8_u = l2_norm(esc_reps_29[idx_L8])
    esc_L8_c = l2_norm(esc_L8_u - esc_L8_u.mean(0, keepdims=True))
    esc_self = esc_L8_c @ esc_L8_c.T
    np.fill_diagonal(esc_self, -1.0)
    esc_nn_median = float(np.median(esc_self.max(axis=1)))

    kept_L8_vals = [x["max_cos_L8"] for x in selected_300]
    kept_emb_vals = [x["max_cos_emb"] for x in selected_300]
    cutoff_score = float(max(x["audit_max_cos"] for x in selected_300))

    print(
        f"[Layer 2 Audit] Kept EXACTLY {len(selected_300)} concepts, dropped {len(dropped_l2)} highest-cosine overlaps!\n"
        f"  Cutoff max(cos_L8, cos_emb) <= {cutoff_score:.4f} (ESC-50 internal L8 NN median={esc_nn_median:.4f})\n"
        f"  Kept 300 L8 max_cos: median={np.median(kept_L8_vals):.4f}, max={max(kept_L8_vals):.4f} | "
        f"Emb max_cos: median={np.median(kept_emb_vals):.4f}, max={max(kept_emb_vals):.4f}\n"
        f"  Domain breakdown: {domain_counts}",
        flush=True,
    )
    print("  Top 12 dropped by Layer-2 semantic cosine audit:", flush=True)
    for d in reversed(dropped_l2[-12:]):
        print(
            f"    DROPPED '{d['concept']}' ({d['domain']}) | L8={d['max_cos_L8']:.3f} ({d['nearest_esc_L8']}) | "
            f"Emb={d['max_cos_emb']:.3f} ({d['nearest_esc_emb']})",
            flush=True,
        )

    audit_json = dict(
        target_n=TARGET_N,
        total_unique_candidates=len(kept_l1) + len(dropped_l1),
        layer1_passed=len(kept_l1),
        layer1_dropped_count=len(dropped_l1),
        layer2_dropped_count=len(dropped_l2),
        cutoff_audit_max_cos=cutoff_score,
        esc50_internal_L8_nn_median=esc_nn_median,
        kept_stats=dict(
            L8_median=float(np.median(kept_L8_vals)),
            L8_max=float(max(kept_L8_vals)),
            emb_median=float(np.median(kept_emb_vals)),
            emb_max=float(max(kept_emb_vals)),
        ),
        domain_counts=domain_counts,
        concepts_300=selected_300,
        dropped_layer1=dropped_l1,
        dropped_layer2=dropped_l2,
        elapsed_seconds=round(time.time() - t0, 1),
    )
    save_json(OUT_DIR / "concepts_300_audited.json", audit_json)
    np.savez_compressed(
        OUT_DIR / "qwen_300concepts_reps.npz",
        prompt_ctx=reps_300,
        layer_names=np.array(read_layer_names),
        concepts=np.array([x["concept"] for x in selected_300]),
        domains=np.array([x["domain"] for x in selected_300]),
    )
    print(f"[Stage 3A DONE] Saved concepts_300_audited.json & qwen_300concepts_reps.npz in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
