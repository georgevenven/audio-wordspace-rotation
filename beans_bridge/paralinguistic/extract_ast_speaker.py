"""Extract frozen AST (MIT/ast-finetuned-audioset-10-10-0.4593) pooled representations
for Task 2A Cross-Word Speaker Matching (1,495 Speech Commands clips) on CPU.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import ASTModel, AutoFeatureExtractor

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "paralinguistic"
CACHE = HERE / "cache"


def main():
    torch.set_num_threads(12)
    ast_dir = ROOT / "models/ast"
    fe = AutoFeatureExtractor.from_pretrained(str(ast_dir), local_files_only=True)
    model = ASTModel.from_pretrained(str(ast_dir), local_files_only=True).eval().requires_grad_(False)

    with np.load(CACHE / "speaker_clips.npz") as f:
        keys = sorted(f.files)
        wavs = [f[k].astype(np.float32) for k in keys]

    out_list = []
    bs = 16
    with torch.inference_mode():
        for i in range(0, len(keys), bs):
            inp = fe(wavs[i : i + bs], sampling_rate=16000, return_tensors="pt")
            emb = model(**inp).pooler_output.numpy().astype(np.float32)
            out_list.append(emb)
            done = min(i + bs, len(keys))
            if done % 256 < bs or done == len(keys):
                print(f"AST speaker_clips: {done}/{len(keys)}", flush=True)

    feats = np.concatenate(out_list, axis=0)
    assert feats.shape == (len(keys), 768) and np.isfinite(feats).all()
    np.savez(HERE / "speaker_ast.npz", keys=np.asarray(keys), emb=feats)
    print(f"Saved paralinguistic/speaker_ast.npz: {feats.shape}", flush=True)


if __name__ == "__main__":
    main()
