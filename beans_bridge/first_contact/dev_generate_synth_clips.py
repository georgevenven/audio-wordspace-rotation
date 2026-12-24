"""First Contact Dev Prep (SYNTHETIC ONLY — ZERO ESC-50 PEEKING!):
Generates 50 temporally diverse non-ESC-50 concepts x 4 clips = 200 clips using cvssp/audioldm2,
trims digital silence, extracts frame-level 0.1 s Dasheng step vectors & step RMS dB,
saves synth_dev_dasheng_steps.npz, and IMMEDIATELY deletes _audioldm2_cache!

Used ONLY for developing prompt wording, cosine clustering threshold tau, and quiet-step dB threshold
(and Stage 2 layer/scale if Gate 1 passes).
"""
import gc
import json
import os
import shutil
import sys
import time
import types
from pathlib import Path

BASE = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
OUT = BASE / "beans_bridge" / "first_contact"
OUT.mkdir(parents=True, exist_ok=True)
AUDIOLDM2_CACHE = OUT / "_audioldm2_cache"

sys.path.insert(0, str(OUT))
sys.path.insert(1, str(BASE / "beans_bridge" / "tta_alignment" / "_pkgs"))
sys.path.insert(2, str(BASE / "extra_pkgs"))

import numpy as np
import torch

from fc_core import SEED, SR_16K, extract_dasheng_01s_steps

# 50 temporally varied non-ESC-50 concepts organized into 5 disjoint 10-way dev groups!
# Each 10-way group mixes steady textures, rhythmic repeats, one-off bursts, and vocal/musical patterns.
SYNTH_DEV_GROUPS = [
    ["waterfall rushing", "metronome clicking", "whip crack", "owl hooting", "electric fan humming",
     "horse galloping", "champagne cork popping", "harp arpeggio", "gravel crunching", "foghorn blowing"],
    ["steam hissing", "woodpecker pecking", "gavel strike", "wolf howling", "air conditioner hum",
     "ping pong rallying", "balloon popping", "accordion chord", "sandpaper scraping", "ship horn"],
    ["river rapids", "tap dancing", "bowling strike", "whale singing", "refrigerator buzzing",
     "heart beating", "camera shutter click", "flute melody", "zipper pulling", "train whistle"],
    ["wind chimes", "drum roll", "door slam", "lion roaring", "fluorescent light buzz",
     "jumping rope", "soda can tab opening", "cello sustained note", "velcro ripping", "brass bugle call"],
    ["boiling kettle whistle", "bouncing basketball", "branch snapping", "duck quacking", "projector whirring",
     "hammering nails", "stapler clicking", "piano chord", "scissors snipping", "gong resonance"],
]

TEMPLATES = [
    "A clear recording of {concept}",
    "The sound of {concept}",
    "{concept} sound effect",
    "Audio clip of {concept}",
]


def _audioldm2_generate_language_model_compat(self, inputs_embeds=None, max_new_tokens=8, **model_kwargs):
    max_new_tokens = max_new_tokens if max_new_tokens is not None else self.language_model.config.max_new_tokens
    attn_mask = model_kwargs.get("attention_mask", None)
    for _ in range(max_new_tokens):
        out = self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attn_mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        next_h = out.hidden_states[-1][:, -1:, :]
        inputs_embeds = torch.cat([inputs_embeds, next_h], dim=1)
        if attn_mask is not None:
            ones = torch.ones((attn_mask.shape[0], 1), device=attn_mask.device, dtype=attn_mask.dtype)
            attn_mask = torch.cat([attn_mask, ones], dim=1)
    return inputs_embeds[:, -max_new_tokens:, :]


def main():
    t0 = time.time()
    out_npz = OUT / "synth_dev_dasheng_steps.npz"
    if out_npz.exists():
        print(f"Already exists: {out_npz}", flush=True)
        return

    concepts = [c for g in SYNTH_DEV_GROUPS for c in g]
    assert len(concepts) == 50 and len(set(concepts)) == 50

    print(f"[FC Dev] Generating 50 concepts x 4 = 200 clips with cvssp/audioldm2 (batch=8, 30 steps)...", flush=True)
    from diffusers import AudioLDM2Pipeline
    AUDIOLDM2_CACHE.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(AUDIOLDM2_CACHE)
    os.environ["HF_HUB_OFFLINE"] = "0"

    pipe = AudioLDM2Pipeline.from_pretrained("cvssp/audioldm2", torch_dtype=torch.float16, cache_dir=str(AUDIOLDM2_CACHE)).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    pipe.generate_language_model = types.MethodType(_audioldm2_generate_language_model_compat, pipe)

    prompts, seeds, cids, gids = [], [], [], []
    for ci, cname in enumerate(concepts):
        gid = ci // 10
        for ti, tmpl in enumerate(TEMPLATES):
            prompts.append(tmpl.format(concept=cname))
            seeds.append(SEED + 10000 + ci * 10 + ti)
            cids.append(ci)
            gids.append(gid)

    wavs = []
    for start in range(0, len(prompts), 8):
        sub_p = prompts[start : start + 8]
        sub_s = seeds[start : start + 8]
        gens = [torch.Generator("cuda").manual_seed(int(s)) for s in sub_s]
        out = pipe(
            sub_p,
            negative_prompt=["Low quality."] * len(sub_p),
            num_inference_steps=30,
            audio_length_in_s=5.0,
            generator=gens,
        )
        for a in out.audios:
            a = np.nan_to_num(np.asarray(a, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
            wavs.append(a[: 5 * SR_16K])
        if (start + 8) % 64 == 0 or start + 8 >= len(prompts):
            print(f"  Generated {min(start+8, len(prompts))}/{len(prompts)} ({time.time()-t0:.0f}s)", flush=True)

    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    shutil.rmtree(AUDIOLDM2_CACHE, ignore_errors=True)
    print("  Deleted _audioldm2_cache immediately after generation.", flush=True)

    print("[FC Dev] Extracting trimmed 0.1 s Dasheng step features for 200 synthetic dev clips...", flush=True)
    import dasheng
    dash = dasheng.dasheng_base().eval().cuda()

    N = len(wavs)
    vecs_pad = np.zeros((N, 50, 768), dtype=np.float16)
    db_pad = np.full((N, 50), -140.0, dtype=np.float32)
    lengths = np.zeros(N, dtype=np.int64)
    durs = np.zeros(N, dtype=np.float32)

    for i, w in enumerate(wavs):
        sv, sdb, dur = extract_dasheng_01s_steps(w, dash, max_steps=50)
        T = len(sv)
        vecs_pad[i, :T] = sv.astype(np.float16)
        db_pad[i, :T] = sdb
        lengths[i] = T
        durs[i] = dur

    del dash, wavs
    gc.collect()
    torch.cuda.empty_cache()

    np.savez_compressed(
        out_npz,
        step_vecs=vecs_pad,
        step_db=db_pad,
        lengths=lengths,
        trim_dur_s=durs,
        class_id=np.array(cids, dtype=np.int64),
        group_id=np.array(gids, dtype=np.int64),
        concepts=np.array(concepts),
    )
    print(f"[FC Dev] Saved {out_npz} ({out_npz.stat().st_size/1e6:.1f} MB) | median trimmed steps={np.median(lengths):.0f} | done in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
