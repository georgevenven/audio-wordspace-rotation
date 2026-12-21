"""Standalone 1-modality vision sanity check: DINOv2-small on CIFAR-10 4-way rotation.

Isolated in vision_rotation/; touches no sealed beans_bridge files.
Uses the exact same 3D reference-span projection, Procrustes word orientation
(lake/salt/rope/tank and pen/wood/soap/moon), random 6656-D placement, same-span
random rotation, independent query turn, and ordinary user chat prompt ('knn')
with greedy first-token + EOT verification as direct/ask.py.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
import transformers

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'bridge'), str(ROOT / 'orient'),
                str(ROOT / 'span'), str(ROOT / 'induction'),
                str(ROOT / 'letters'), str(ROOT / 'speak')]

from common import H, save, jread
from rotate import Carrier
from geometry import directions, change
from carrier import mix
from orient.arrange import NATIVE, vocab
from speak.prompt import MIX
from metrics import boot_means

F = ROOT / 'vision_rotation'
MODEL_ID = 'facebook/dinov2-small'
N_PER_CLASS = 100
N_EPISODES = 200
ARMS = ('rigid', 'spun', 'other', 'random', 'broken')


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def extract_embeddings():
    emb_path = F / 'embeddings.npz'
    if emb_path.exists():
        d = np.load(emb_path)
        print('Loaded cached embeddings:', d['x'].shape)
        return d['x'], d['y'], d['idx']

    ds = torchvision.datasets.CIFAR10(root=str(F / 'cifar10'), train=False, download=False)
    targets = np.array(ds.targets)
    chosen_idx = []
    chosen_y = []
    for c in range(10):
        ix = np.flatnonzero(targets == c)[:N_PER_CLASS]
        chosen_idx.extend(ix.tolist())
        chosen_y.extend([c] * len(ix))
    chosen_idx = np.array(chosen_idx, dtype=np.int64)
    chosen_y = np.array(chosen_y, dtype=np.int64)

    t0 = time.time()
    proc = transformers.AutoImageProcessor.from_pretrained(MODEL_ID)
    model = transformers.AutoModel.from_pretrained(MODEL_ID)
    model.eval()
    print(f'Loaded {MODEL_ID} on CPU in {time.time()-t0:.1f}s')

    feats = []
    batch_size = 50
    t1 = time.time()
    with torch.no_grad():
        for start in range(0, len(chosen_idx), batch_size):
            imgs = [ds[int(i)][0] for i in chosen_idx[start:start + batch_size]]
            inp = proc(images=imgs, return_tensors='pt')
            out = model(**inp).last_hidden_state[:, 0, :].cpu().numpy().astype(np.float32)
            feats.append(out)
            if (start + batch_size) % 200 == 0:
                print(f'Embedded {start+batch_size}/{len(chosen_idx)} ({time.time()-t1:.1f}s)')
    x = np.concatenate(feats, axis=0)
    np.savez(emb_path, x=x, y=chosen_y, idx=chosen_idx)
    print(f'Saved {emb_path}: shape={x.shape} in {time.time()-t1:.1f}s')
    return x, chosen_y, chosen_idx


def build_episodes():
    x, y, orig_idx = extract_embeddings()
    anchors = vocab()  # (8, 6656): 0..3 = lake,salt,rope,tank; 4..7 = pen,wood,soap,moon
    rng = np.random.default_rng(20261220)
    by_class = {c: np.flatnonzero(y == c) for c in range(10)}
    # Reserve first 20 images per class as unique queries (20 * 10 = 200 unique queries),
    # remaining 80 images per class as reference pool (zero overlap with queries!).
    query_pool = [(c, int(by_class[c][k])) for k in range(20) for c in range(10)]
    rng.shuffle(query_pool)
    ref_pool = {c: by_class[c][20:] for c in range(10)}

    episodes = []
    max_cos_err = 0.0
    for ep_id, (q_class, q_idx) in enumerate(query_pool):
        other_classes = rng.choice([c for c in range(10) if c != q_class], size=3, replace=False).tolist()
        classes = [q_class] + other_classes
        perm = rng.permutation(4).tolist()
        classes = [classes[i] for i in perm]
        truth = classes.index(q_class)
        ref_indices = [int(rng.choice(ref_pool[c])) for c in classes]
        assert q_idx not in ref_indices

        raw = x[ref_indices + [q_idx]].astype(np.float64)
        # Center by 4-reference mean and unit-normalize, then project query onto 3D reference span
        centered = raw - raw[:4].mean(0, keepdims=True)
        h = unit(centered).astype(np.float32)
        u = directions(h[:4])
        assert u.shape[0] == 3
        v = change(h, 'span', u)

        # Direct cosine on projected geometry
        sims = (unit(v[:4]) @ unit(v[4]))
        nearest = int(np.argmax(sims))
        sorted_sims = np.sort(sims)
        gap = float(sorted_sims[-1] - sorted_sims[-2])

        # Orientations scaled by 5 * NATIVE (exact match to orient/arrange.py & direct/ask.py)
        scale = 5.0 * NATIVE
        primary = Carrier(v[:4], anchors[:4])
        second = Carrier(v[:4], anchors[4:])
        slots = {
            'rigid': (primary.place(v).astype(np.float32) * scale),
            'spun': (primary.place(v, rotate=True).astype(np.float32) * scale),
            'other': (second.place(v).astype(np.float32) * scale),
            'random': (mix(v, 1000).astype(np.float32) * scale),
            'broken': (primary.place(v, broken=True).astype(np.float32) * scale),
        }

        # Geometry audit: exact norms & pairwise cosines preserved across rigid/spun/other/random
        q_cos = unit(slots['rigid']) @ unit(slots['rigid']).T
        norms = np.linalg.norm(slots['rigid'].astype(np.float64), axis=1)
        for tag, s in slots.items():
            assert s.shape == (5, 6656) and np.isfinite(s).all()
            assert np.allclose(np.linalg.norm(s.astype(np.float64), axis=1), norms, atol=2e-5, rtol=0)
            if tag == 'broken':
                assert np.array_equal(s[:4], slots['rigid'][:4])
                continue
            err = float(np.max(np.abs(unit(s) @ unit(s).T - q_cos)))
            assert err < 1e-6, f'{ep_id} {tag} err={err}'
            max_cos_err = max(max_cos_err, err)

        order = MIX[ep_id % 4]
        episodes.append(dict(
            id=f'V{ep_id:03d}',
            ep_id=ep_id,
            q_class=int(q_class),
            q_orig_idx=int(orig_idx[q_idx]),
            ref_classes=[int(c) for c in classes],
            ref_orig_idx=[int(orig_idx[i]) for i in ref_indices],
            truth=int(truth),
            nearest=int(nearest),
            gap=gap,
            order=order,
            sha={t: H(s.tobytes()) for t, s in slots.items()},
        ))

    plan = dict(model=MODEL_ID, dataset='CIFAR-10 test', n_episodes=len(episodes),
                max_cosine_error=max_cos_err, arms=list(ARMS), episodes=episodes)
    save(F / 'plan.json', plan)
    cos_acc = np.mean([e['nearest'] == e['truth'] for e in episodes])
    print(f'Prepared {len(episodes)} episodes, max_cos_err={max_cos_err:.2e}, DINOv2 cosine acc={cos_acc:.4f}')


def slots_for_episode(ep, x, orig_to_pos, anchors):
    ref_pos = [orig_to_pos[i] for i in ep['ref_orig_idx']]
    q_pos = orig_to_pos[ep['q_orig_idx']]
    raw = x[ref_pos + [q_pos]].astype(np.float64)
    centered = raw - raw[:4].mean(0, keepdims=True)
    h = unit(centered).astype(np.float32)
    u = directions(h[:4])
    v = change(h, 'span', u)
    scale = 5.0 * NATIVE
    primary = Carrier(v[:4], anchors[:4])
    second = Carrier(v[:4], anchors[4:])
    slots = {
        'rigid': (primary.place(v).astype(np.float32) * scale),
        'spun': (primary.place(v, rotate=True).astype(np.float32) * scale),
        'other': (second.place(v).astype(np.float32) * scale),
        'random': (mix(v, 1000).astype(np.float32) * scale),
        'broken': (primary.place(v, broken=True).astype(np.float32) * scale),
    }
    for t, s in slots.items():
        assert H(s.tobytes()) == ep['sha'][t]
    return slots


def run_glimmer():
    from letters.transfer import Listener
    plan = jread(F / 'plan.json')
    d = np.load(F / 'embeddings.npz')
    x, orig_idx = d['x'], d['idx']
    orig_to_pos = {int(v): i for i, v in enumerate(orig_idx)}
    anchors = vocab()

    out_path = F / 'outputs.jsonl'
    done = {}
    if out_path.exists():
        for line in out_path.open():
            r = json.loads(line)
            done[r['id']] = r

    with Listener() as g, out_path.open('a') as fp:
        for i, ep in enumerate(plan['episodes'], 1):
            if ep['id'] in done:
                continue
            slots = slots_for_episode(ep, x, orig_to_pos, anchors)
            views = {t: g.run('knn', ep['order'], slots[t], True) for t in ARMS}
            rec = dict(id=ep['id'], views=views)
            print(json.dumps(rec, allow_nan=False, separators=(',', ':')), file=fp, flush=True)
            if i == 1 or i % 25 == 0 or i == len(plan['episodes']):
                print(f'vision {i}/{len(plan["episodes"])} {g.report()}', flush=True)


def score():
    plan = jread(F / 'plan.json')
    recs = {r['id']: r for r in map(json.loads, (F / 'outputs.jsonl').open())}
    assert len(recs) == len(plan['episodes'])

    y = np.array([e['truth'] for e in plan['episodes']])
    nn = np.array([e['nearest'] for e in plan['episodes']])
    groups = np.array([e['id'] for e in plan['episodes']])  # every query image is unique

    values = {'cosine': (nn == y).astype(float)}
    for t in ARMS:
        first = np.array([recs[e['id']]['views'][t]['prediction'] for e in plan['episodes']])
        stopped = np.array([bool(recs[e['id']]['views'][t].get('stopped', False)) for e in plan['episodes']])
        forced = np.array([recs[e['id']]['views'][t]['forced'] for e in plan['episodes']])
        mass = np.array([recs[e['id']]['views'][t]['mass'] for e in plan['episodes']])
        clean = np.where((first >= 0) & stopped, first, -1)
        values[f'{t}_valid'] = (first >= 0).astype(float)
        values[f'{t}_complete'] = (clean >= 0).astype(float)
        values[f'{t}_correct'] = (clean == y).astype(float)
        values[f'{t}_agrees'] = (clean == nn).astype(float)
        values[f'{t}_first_correct'] = (first == y).astype(float)
        values[f'{t}_forced_correct'] = (forced == y).astype(float)
        values[f'{t}_mass'] = mass
        if t != 'rigid':
            values[f'over_{t}'] = values['rigid_correct'] - values[f'{t}_correct']
            values[f'match_over_{t}'] = values['rigid_agrees'] - values[f'{t}_agrees']
    values['over_cosine'] = values['rigid_correct'] - values['cosine']

    table = np.column_stack(list(values.values()))
    bounds = np.quantile(boot_means(table, groups, seed=36877), [0.025, 0.975], axis=0)
    stats = {}
    for i, k in enumerate(values):
        col = table[:, i]
        entry = dict(mean=float(col.mean()), ci95=bounds[:, i].tolist())
        if not k.endswith('_mass'):
            entry.update(total=int(col.sum()), plus=int((col > 0).sum()), minus=int((col < 0).sum()))
        stats[k] = entry

    result = dict(model=MODEL_ID, dataset='CIFAR-10 test', n=len(plan['episodes']),
                  max_cosine_error=plan['max_cosine_error'], metrics=stats)
    save(F / 'scores.json', result)
    print('=== VISION ROTATION (DINOv2-small on CIFAR-10, N=200) ===')
    for k in ['cosine', 'rigid_correct', 'other_correct', 'spun_correct', 'random_correct', 'broken_correct',
              'rigid_complete', 'random_complete', 'rigid_agrees', 'spun_agrees', 'random_agrees',
              'over_random', 'over_spun', 'over_broken', 'over_other', 'over_cosine']:
        v = stats[k]
        print(f"{k:18s} mean={v['mean']:+.4f} total={v['total']:4d} (+{v['plus']}/-{v['minus']}) ci95=[{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}]")


if __name__ == '__main__':
    cmd = sys.argv[1]
    {'prepare': build_episodes, 'run': run_glimmer, 'score': score}[cmd]()
