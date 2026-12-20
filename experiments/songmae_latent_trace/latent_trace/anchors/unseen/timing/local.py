"""No API calls. Estimate timing and Ward baselines on fixed, distinct recordings."""
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from songmae_lab import presets
from songmae_lab.annotations import gt_units, load_annotations, recording_stem
from songmae_lab.spectra import load_spec
from songmae_lab.model import SongMAEBackend
from songmae_lab.prep import smooth_mode, code_spans

D = Path(__file__).resolve().parent
sys.path[:0] = [str(D), str(D.parent)]
from note_events import detect, ward
from score import score, verify, validate, oracle, f1, write_csv
from prepare import SNAPSHOT


def run():
    verify(D)
    verify()
    model_path = (
        Path.home()
        / ".cache/huggingface/hub/models--georgeven--songmae-base-32x1/snapshots"
        / SNAPSHOT
    )
    model = SongMAEBackend(model_source=str(model_path), layers=(5,))
    selection = json.loads((D.parent / "selection.json").read_text())
    sample = json.loads((D / "sample.json").read_text())
    (D / "acoustic").mkdir(exist_ok=True)
    rows = []
    for k, g in selection.items():
        cfg = presets.SPECIES[k]
        annotations = {
            recording_stem(r): r
            for r in load_annotations(presets.DEFAULT_ANNOTATIONS_DIR / cfg.annotations)[
                "recordings"
            ]
        }

        def get(item):
            start = item.get("start", 0)
            spec = load_spec(presets.DEFAULT_SPEC_ROOT / cfg.spec_dir / (item["name"] + ".npy"))[
                :, start : start + 1000
            ]
            return spec, model.embed_spectrogram(spec, layers=(5,))[0]

        fit = np.concatenate([get(item)[1] for item in g["fit"]])
        pca = PCA(64, whiten=True, random_state=0).fit(fit)
        km = KMeans(16, n_init=5, random_state=0).fit(pca.transform(fit))
        print(k, "fit", fit.shape, flush=True)
        for item in g["held_out"] + sample[k]:
            spec, feat = get(item)
            spans = code_spans(
                smooth_mode(km.predict(pca.transform(feat)), 16, half_width=5), 16, min_frames=6
            )
            edges = np.array([5 * a for a, b, t in spans] + [5000])
            events = detect(spec)
            means = np.asarray([feat[a // 5 : b // 5].mean(0) for a, b in events])
            if "id" in item:
                clip = item["id"]
                saved = json.loads((D.parent / "cache" / (clip + ".json")).read_text())[
                    "code_spans"
                ]
                assert np.array_equal(
                    edges, [round(s["start_s"] * 1000) for s in saved] + [5000]
                ), clip
                assert np.array_equal(spec, np.load(D.parent / "cache" / (clip + ".npy")))
                np.savez_compressed(
                    D / "acoustic" / (clip + ".npz"), means=means, bounds=np.asarray(events)
                )
                continue
            labels = ward(means)
            units = [(a, b, str(t)) for (a, b), t in zip(events, labels, strict=True)]
            source = sorted(gt_units(annotations[item["name"]]))
            ref = [(1000 * a, 1000 * b, t) for a, b, t in source if b > a]
            validate(ref)
            sc, _ = score(units, ref, edges)
            rows.append(
                dict(
                    species=k,
                    **item,
                    ignored=len(source) - len(ref),
                    spans=len(spans),
                    reference=len(ref),
                    predicted=len(units),
                    grid_recall20=sc["max_hits20"] / len(ref),
                    grid_f1_20=sc["grid_f1_20"],
                    hits20=sc["hits20"],
                    f1_20=sc["f1_20"],
                    f1_50=sc["f1_50"],
                    event_f1=sc["event_f1"],
                    voiced_iou=sc["voiced_iou"],
                    ward_joint_f1=sc["joint_f1"],
                    ward_ari=sc["ari"],
                    ward_nmi=sc["nmi"]
                )
            )
            if len(rows) % 50 == 0:
                print(k, len(rows), "processed", flush=True)
        write_csv(D / "local.csv", rows)
        print(
            k,
            {
                name: round(float(np.mean([r[name] for r in rows if r["species"] == k])), 4)
                for name in (
                    "grid_recall20",
                    "grid_f1_20",
                    "f1_20",
                    "f1_50",
                    "event_f1",
                    "ward_joint_f1",
                    "ward_ari",
                )
            },
            flush=True,
        )
    assert len(rows) == 300
    print(
        "total human",
        sum(r["reference"] for r in rows),
        "nonpositive",
        sum(r["ignored"] for r in rows),
    )


if __name__ == "__main__":
    run()
