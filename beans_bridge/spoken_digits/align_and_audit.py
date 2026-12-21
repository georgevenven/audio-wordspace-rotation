"""Fit closed-form orthogonal Procrustes / polar alignment from 10 eSpeak NG HuBERT prototypes
directly into Glimmer's 10 written digit word embeddings (' zero'..' nine').
Zero real human speech is used in fitting.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bridge"))
from common import H, jread, save
from token_check import Vocabulary
from vectors import MODEL, gguf, render

HERE = ROOT / "spoken_digits"
DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
SUMS = [str(i) for i in range(19)]
CMPS = ["First", "Second", "Equal"]


def prompt_spec(task):
    if task == "single":
        p = "What digit is this number word? Reply with only a single digit from 0 to 9.\nNumber: @"
        return render(p), [str(i) for i in range(10)], 1
    if task == "add":
        p = "Add the two spoken numbers. Reply with only the integer sum.\nFirst number: @\nSecond number: @"
        return render(p), SUMS, 2
    if task == "compare":
        p = (
            "Compare the two spoken numbers. Which spoken number is larger? "
            "Reply with only one word: First, Second, or Equal.\nFirst number: @\nSecond number: @"
        )
        return render(p), CMPS, 2
    raise ValueError(task)


def check_prompts(vocab):
    info = {}
    for task in ("single", "add", "compare"):
        raw, options, n_slots = prompt_spec(task)
        ids = vocab.toks(raw)
        where = np.flatnonzero(ids == vocab.token(" @"))
        assert len(where) == n_slots, (task, where)
        opt_tokens = [vocab.token(o) for o in options]
        # Verify exact token-substitution parity for literal digit words
        for w in DIGITS[:3]:
            alt_raw = raw.replace(" @", " " + w)
            alt_ids = vocab.toks(alt_raw)
            exp_ids = ids.copy()
            exp_ids[where] = vocab.token(" " + w)
            assert np.array_equal(alt_ids, exp_ids), (task, w)
        info[task] = dict(
            prompt_sha=H(raw),
            tokens=int(len(ids)),
            slots=where.tolist(),
            options=options,
            option_tokens=opt_tokens,
        )
    return info


def lexicon(vocab):
    table = gguf.GGUFReader(str(ROOT / "models" / MODEL))
    emb = next(r for r in table.tensors if r.name == "token_embd.weight")
    rows = []
    for w in DIGITS:
        tok = vocab.token(" " + w)
        rows.append(gguf.dequantize(emb.data[tok : tok + 1], emb.tensor_type)[0])
    return np.stack(rows)


def unit(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    assert np.all(n > 1e-10)
    return x / n


def frame(a):
    """Exact switch/align.py orthogonal polar frame (rank K-1 for K=10 words)."""
    origin = a.astype(np.float64).mean(0)
    c = a.astype(np.float64) - origin
    u, s, vt = np.linalg.svd(c, full_matrices=False)
    assert s[-2] > s[0] * 1e-7 and s[-1] < 1e-8 * s[0], s
    f = u[:, :-1] @ vt[:-1]
    assert np.allclose(f @ f.T, np.eye(len(c)) - 1.0 / len(c), atol=1e-8)
    radius = float(np.linalg.norm(c, axis=-1).mean())
    return origin, f, radius, s


def embed_words(x, bank, words):
    mean_a, a, _, _ = frame(bank)
    mean_b, b, r, _ = frame(words)
    signals = (x.astype(np.float64) - mean_a) @ a.T
    signed = unit(signals)
    projected = signed @ b
    assert np.allclose(projected @ b.T, signed, atol=1e-8)
    assert np.allclose(np.linalg.norm(projected, axis=-1), 1.0, atol=1e-8)
    return (mean_b + r * projected).astype(np.float32), signals


def main():
    with Vocabulary() as vocab:
        pinfo = check_prompts(vocab)
        words = lexicon(vocab)

    with np.load(HERE / "acoustics.npz") as f:
        bank = f["prototypes"].astype(np.float64)
        x = f["signals"].astype(np.float64)
        keys = [str(k) for k in f["keys"]]

    _, _, r_a, s_a = frame(bank)
    mean_b, b_frame, r_b, s_b = frame(words)

    # 1. Primary closed-form map (synthetic HuBERT prototypes -> Glimmer digit words)
    mapped, polar_scores = embed_words(x, bank, words)

    # 2. Cyclically shifted dictionary control: spoken digit d -> word (d+1) % 10
    shifted_words = np.roll(words, -1, axis=0)
    shifted, polar_shifted = embed_words(x, bank, shifted_words)
    assert np.array_equal(polar_scores, polar_shifted)
    assert np.array_equal(
        ((shifted.astype(np.float64) - mean_b) @ b_frame.T).argmax(1),
        (polar_scores.argmax(1) + 1) % 10,
    )
    assert np.array_equal(
        ((mapped.astype(np.float64) - mean_b) @ b_frame.T).argmax(1),
        polar_scores.argmax(1),
    )

    # 3. Scrambled coordinates control (permute & sign-flip acoustic coordinates)
    rng = np.random.default_rng(73631019)
    perm_c = rng.permutation(x.shape[1])
    signs_c = rng.choice([-1.0, 1.0], size=x.shape[1])
    x_scrambled = (x - bank.mean(0))[:, perm_c] * signs_c + bank.mean(0)
    scrambled, polar_scrambled = embed_words(x_scrambled, bank, words)

    # 4. Verify exact invariance under shared orthogonal permutation of acoustic coordinates
    perm_inv = rng.permutation(bank.shape[1])
    rerun, _ = embed_words(x[:, perm_inv], bank[:, perm_inv], words)
    max_perm_diff = float(np.max(np.abs(rerun - mapped)))
    assert max_perm_diff < 1e-5, max_perm_diff

    # Plain centered cosine to synthetic prototypes (diagnostic ceiling)
    plain_cos = unit(x - bank.mean(0)) @ unit(bank - bank.mean(0)).T

    # Check diagnostic accuracies on the 500 single-slot trials
    single_plan = jread(HERE / "single_plan.json")
    idx_map = {k: i for i, k in enumerate(keys)}
    acc_plain = np.mean([int(np.argmax(plain_cos[idx_map[c["key"]]])) == c["digit"] for c in single_plan])
    acc_polar = np.mean([int(np.argmax(polar_scores[idx_map[c["key"]]])) == c["digit"] for c in single_plan])
    acc_scram = np.mean([int(np.argmax(polar_scrambled[idx_map[c["key"]]])) == c["digit"] for c in single_plan])

    np.savez(
        HERE / "slots.npz",
        keys=np.asarray(keys),
        lexicon=words.astype(np.float32),
        centroid=mean_b.astype(np.float32),
        mapped=mapped,
        scrambled=scrambled,
        shifted=shifted,
    )

    geom = {
        k: dict(
            plain_pred=int(np.argmax(plain_cos[i])),
            polar_pred=int(np.argmax(polar_scores[i])),
            scrambled_pred=int(np.argmax(polar_scrambled[i])),
            plain_cos=plain_cos[i].astype(float).tolist(),
            polar_scores=polar_scores[i].astype(float).tolist(),
            mapped_sha=H(mapped[i].tobytes()),
            scrambled_sha=H(scrambled[i].tobytes()),
            shifted_sha=H(shifted[i].tobytes()),
        )
        for i, k in enumerate(keys)
    }
    save(HERE / "geometry.json", geom, True)
    audit = dict(
        digits=DIGITS,
        n_human_clips=len(keys),
        prompts=pinfo,
        bank_singular_values=np.round(s_a, 5).tolist(),
        word_singular_values=np.round(s_b, 5).tolist(),
        word_radius=r_b,
        max_coord_perm_diff=max_perm_diff,
        single_500_plain_cosine_acc=float(acc_plain),
        single_500_polar_acc=float(acc_polar),
        single_500_scrambled_acc=float(acc_scram),
    )
    save(HERE / "audit.json", audit, True)
    print(
        f"Aligned {len(keys)} human digit clips | max_perm_diff={max_perm_diff:.2e} | "
        f"500-clip plain cosine={100*acc_plain:.2f}%, polar={100*acc_polar:.2f}%, scrambled={100*acc_scram:.2f}%"
    )


if __name__ == "__main__":
    main()
