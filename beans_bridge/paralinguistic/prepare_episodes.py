"""Prepare paralinguistic audio caches and 4-way episodes:
- Task 2A: 4-Way Cross-Word Speaker Matching (Speech Commands v0.02 test split)
- Task 2B: 4-Way Cross-Speaker Emotion Matching (RAVDESS speech: angry, happy, sad, neutral)
"""
import glob
import io
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import H, rank, save

HERE = ROOT / "paralinguistic"
CACHE = HERE / "cache"
SC_DIR = ROOT / "spoken_digits/cache/data/test"
MIX = ("BDAC", "CABD", "DBCA", "ACDB")
EMOTIONS = ["angry", "happy", "sad", "neutral"]


def prepare_speaker_matching(n_eval=320, n_pilot=20, seed=20261222):
    files = sorted(glob.glob(str(SC_DIR / "*.parquet")))
    assert len(files) == 6
    wavs = {}
    meta = {}
    seen_sha = set()
    for f in files:
        tbl = pq.read_table(f, columns=["audio", "label", "file", "speaker_id"])
        for row in tbl.to_pylist():
            raw = row["audio"]["bytes"]
            sha = H(raw)
            if sha in seen_sha:
                continue
            y, sr = sf.read(io.BytesIO(raw), dtype="float32")
            if sr != 16000 or y.ndim != 1 or not (800 <= len(y) <= 16000):
                continue
            if not np.isfinite(y).all() or float(np.max(np.abs(y))) <= 0.005:
                continue
            seen_sha.add(sha)
            key = rank("para-spk-clip", sha + row["file"])[:24]
            wavs[key] = y
            meta[key] = dict(
                word=row["label"],
                speaker=row["speaker_id"],
                file=row["file"],
                sha=sha,
                samples=int(len(y)),
            )

    by_spk_word = defaultdict(lambda: defaultdict(list))
    for k, m in sorted(meta.items()):
        by_spk_word[m["speaker"]][m["word"]].append(k)

    # Speakers with >= 3 distinct words make clean cross-word episodes
    eligible_spks = sorted(s for s, wd in by_spk_word.items() if len(wd) >= 3)
    print(f"[2A Speaker] Total unique SC clips: {len(wavs)}, eligible speakers (>=3 words): {len(eligible_spks)}")

    rng = np.random.default_rng(seed)

    def build_episodes(n_eps, prefix, spk_pool):
        # Balanced (target in 0..3) x (order in MIX)
        cells = [(t, MIX[o]) for t in range(4) for o in range(4)]
        schedule = (cells * ((n_eps + len(cells) - 1) // len(cells)))[:n_eps]
        rng.shuffle(schedule)

        query_spk_use = Counter()
        clip_use = Counter()
        episodes = []
        for idx, (target, order) in enumerate(schedule):
            # Pick query speaker minimizing reuse
            cand_q = list(spk_pool)
            rng.shuffle(cand_q)
            cand_q.sort(key=lambda s: query_spk_use[s])
            q_spk = cand_q[0]

            # Pick 3 distractor speakers
            others = [s for s in spk_pool if s != q_spk]
            d_spks = list(rng.choice(others, size=3, replace=False))
            ref_spks = d_spks[:target] + [q_spk] + d_spks[target:]
            assert len(set(ref_spks)) == 4 and ref_spks[target] == q_spk

            # Pick query word FIRST, then ensure NO reference uses that word (strict zero lexical leakage!)
            q_words = sorted(by_spk_word[q_spk].keys())
            q_word = q_words[int(rng.integers(len(q_words)))]
            q_cands = sorted(by_spk_word[q_spk][q_word], key=lambda k: (clip_use[k], k))
            q_clip = q_cands[0]

            ref_clips = []
            ref_words = []
            used_ref_words = {q_word}
            for s in ref_spks:
                # Prefer a word distinct from q_word AND distinct from other ref words
                avail = [w for w in sorted(by_spk_word[s].keys()) if w not in used_ref_words]
                if not avail:
                    avail = [w for w in sorted(by_spk_word[s].keys()) if w != q_word]
                assert avail, f"No non-query word for speaker {s}"
                w = avail[int(rng.integers(len(avail)))]
                cands = sorted(by_spk_word[s][w], key=lambda k: (clip_use[k], k))
                c = cands[0]
                ref_clips.append(c)
                ref_words.append(w)
                used_ref_words.add(w)

            assert q_word not in ref_words
            all_clips = ref_clips + [q_clip]
            assert len({meta[c]["sha"] for c in all_clips}) == 5
            query_spk_use[q_spk] += 1
            for c in all_clips:
                clip_use[c] += 1

            episodes.append(
                dict(
                    episode_id=f"{prefix}{idx:04d}",
                    clips=all_clips,
                    target=int(target),
                    order=order,
                    query_speaker=q_spk,
                    ref_speakers=ref_spks,
                    query_word=q_word,
                    ref_words=ref_words,
                    clip_shas=[meta[c]["sha"] for c in all_clips],
                )
            )
        return episodes

    # Split 20 pilot speakers separately from eval pool? Better: use 20 distinct speakers for pilot if wanted,
    # or just 20 pilot episodes + 320 eval episodes over all 241 eligible speakers.
    pilot_eps = build_episodes(n_pilot, "spkp", eligible_spks)
    eval_eps = build_episodes(n_eval, "spk", eligible_spks)

    needed = sorted({c for ep in (pilot_eps + eval_eps) for c in ep["clips"]})
    print(
        f"[2A Speaker] Planned {len(eval_eps)} eval + {len(pilot_eps)} pilot episodes | "
        f"unique clips: {len(needed)} | unique query speakers in eval: {len(set(e['query_speaker'] for e in eval_eps))}"
    )
    return {k: wavs[k] for k in needed}, {k: meta[k] for k in needed}, eval_eps, pilot_eps


def prepare_emotion_matching(n_eval=320, n_pilot=20, seed=20261223):
    files = sorted(glob.glob(str(CACHE / "data/*.parquet")))
    assert len(files) == 2
    wavs = {}
    meta = {}
    seen_sha = set()
    for f in files:
        tbl = pq.read_table(
            f,
            columns=["audio", "vocal_channel", "emotion", "emotional_intensity", "statement", "repetition", "actor", "gender"],
        )
        for row in tbl.to_pylist():
            if row["vocal_channel"] != "speech" or row["emotion"] not in EMOTIONS:
                continue
            raw = row["audio"]["bytes"]
            sha = H(raw)
            if sha in seen_sha:
                continue
            y, sr = sf.read(io.BytesIO(raw), dtype="float32")
            if y.ndim == 2:
                y = y.mean(axis=1)
            if sr == 48000:
                y = resample_poly(y, 1, 3).astype(np.float32)
                sr = 16000
            assert sr == 16000 and np.isfinite(y).all()
            seen_sha.add(sha)
            key = rank("para-emo-clip", sha)[:24]
            wavs[key] = y
            meta[key] = dict(
                emotion=row["emotion"],
                intensity=row["emotional_intensity"],
                statement=row["statement"],
                repetition=row["repetition"],
                actor=int(row["actor"]),
                gender=row["gender"],
                sha=sha,
                samples=int(len(y)),
            )

    print(
        f"[2B Emotion] Loaded {len(wavs)} RAVDESS clips across {len(set(m['actor'] for m in meta.values()))} actors | "
        f"counts: {dict(Counter((m['emotion'], m['intensity']) for m in meta.values()))}"
    )

    def build_episodes(n_eps, prefix, intensity_mode, rng):
        # intensity_mode: 'strong' -> strong for angry/happy/sad + normal for neutral (96 each)
        #                 'all'    -> all intensities
        by_key = defaultdict(list)  # (gender, statement, emotion, actor) -> [clip_keys]
        actors_by_gender = defaultdict(set)
        stmts = sorted({m["statement"] for m in meta.values()})
        for k, m in sorted(meta.items()):
            if intensity_mode == "strong" and m["emotion"] != "neutral" and m["intensity"] != "strong":
                continue
            by_key[(m["gender"], m["statement"], m["emotion"], m["actor"])].append(k)
            actors_by_gender[m["gender"]].add(m["actor"])
        actors_by_gender = {g: sorted(s) for g, s in actors_by_gender.items()}
        assert all(len(s) == 12 for s in actors_by_gender.values())

        cells = [
            (t, MIX[o], emo, g, st)
            for t in range(4)
            for o in range(4)
            for emo in EMOTIONS
            for g in ("female", "male")
            for st in stmts
        ]
        # 4 * 4 * 4 * 2 * 2 = 256 cells! Repeat & shuffle for exact balance
        rng.shuffle(cells)
        schedule = (cells * ((n_eps + len(cells) - 1) // len(cells)))[:n_eps]
        # Ensure exact balance of (target, order)
        to_cells = [(t, MIX[o]) for t in range(4) for o in range(4)]
        to_sched = (to_cells * ((n_eps + len(to_cells) - 1) // len(to_cells)))[:n_eps]
        rng.shuffle(to_sched)
        emo_sched = (EMOTIONS * ((n_eps + 3) // 4))[:n_eps]
        rng.shuffle(emo_sched)
        gen_sched = (["female", "male"] * ((n_eps + 1) // 2))[:n_eps]
        rng.shuffle(gen_sched)
        st_sched = (stmts * ((n_eps + 1) // 2))[:n_eps]
        rng.shuffle(st_sched)

        clip_use = Counter()
        q_actor_use = Counter()
        episodes = []
        for idx in range(n_eps):
            target, order = to_sched[idx]
            target_emo = emo_sched[idx]
            gender = gen_sched[idx]
            stmt = st_sched[idx]

            # 5 strictly distinct actors of the SAME gender speaking the SAME statement!
            g_actors = list(actors_by_gender[gender])
            rng.shuffle(g_actors)
            g_actors.sort(key=lambda a: q_actor_use[a])
            q_actor = g_actors[0]
            other_actors = [a for a in g_actors if a != q_actor]
            ref_actors = list(rng.choice(other_actors, size=4, replace=False))
            assert q_actor not in ref_actors and len(set(ref_actors)) == 4

            other_emos = [e for e in EMOTIONS if e != target_emo]
            rng.shuffle(other_emos)
            ref_emos = other_emos[:target] + [target_emo] + other_emos[target:]
            assert ref_emos[target] == target_emo and set(ref_emos) == set(EMOTIONS)

            def pick(emo, actor):
                cands = sorted(by_key[(gender, stmt, emo, actor)], key=lambda k: (clip_use[k], k))
                assert cands
                return cands[0]

            ref_clips = [pick(e, a) for e, a in zip(ref_emos, ref_actors)]
            q_clip = pick(target_emo, q_actor)
            all_clips = ref_clips + [q_clip]
            assert len({meta[c]["actor"] for c in all_clips}) == 5
            assert len({meta[c]["statement"] for c in all_clips}) == 1
            assert len({meta[c]["gender"] for c in all_clips}) == 1
            assert len({meta[c]["sha"] for c in all_clips}) == 5

            q_actor_use[q_actor] += 1
            for c in all_clips:
                clip_use[c] += 1

            episodes.append(
                dict(
                    episode_id=f"{prefix}{idx:04d}",
                    clips=all_clips,
                    target=int(target),
                    order=order,
                    query_emotion=target_emo,
                    ref_emotions=ref_emos,
                    query_actor=int(q_actor),
                    ref_actors=[int(a) for a in ref_actors],
                    gender=gender,
                    statement=stmt,
                    clip_shas=[meta[c]["sha"] for c in all_clips],
                )
            )
        return episodes

    rng_s = np.random.default_rng(seed)
    rng_a = np.random.default_rng(seed + 100)
    pilot_strong = build_episodes(n_pilot, "emops", "strong", rng_s)
    eval_strong = build_episodes(n_eval, "emo", "strong", rng_s)
    pilot_all = build_episodes(n_pilot, "emopa", "all", rng_a)
    eval_all = build_episodes(n_eval, "emoa", "all", rng_a)

    print(
        f"[2B Emotion] Planned {len(eval_strong)} eval (strong+neutral) and {len(eval_all)} eval (all) episodes | "
        f"all 5 actors distinct, same gender, same statement"
    )
    return wavs, meta, eval_strong, pilot_strong, eval_all, pilot_all


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    spk_wavs, spk_meta, spk_eval, spk_pilot = prepare_speaker_matching()
    emo_wavs, emo_meta, emo_eval_s, emo_pilot_s, emo_eval_a, emo_pilot_a = prepare_emotion_matching()

    np.savez(CACHE / "speaker_clips.npz", **{k: spk_wavs[k] for k in sorted(spk_wavs)})
    np.savez(CACHE / "emotion_clips.npz", **{k: emo_wavs[k] for k in sorted(emo_wavs)})
    save(HERE / "speaker_meta.json", spk_meta, True)
    save(HERE / "speaker_eval_plan.json", spk_eval, True)
    save(HERE / "speaker_pilot_plan.json", spk_pilot, True)
    save(HERE / "emotion_meta.json", emo_meta, True)
    save(HERE / "emotion_eval_strong_plan.json", emo_eval_s, True)
    save(HERE / "emotion_pilot_strong_plan.json", emo_pilot_s, True)
    save(HERE / "emotion_eval_all_plan.json", emo_eval_a, True)
    save(HERE / "emotion_pilot_all_plan.json", emo_pilot_a, True)
    print("Saved all paralinguistic audio caches and episode plans successfully.")


if __name__ == "__main__":
    main()
