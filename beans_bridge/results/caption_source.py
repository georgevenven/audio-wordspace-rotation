"""Recheck the biological-caption lead with species-only and within-name controls."""
from collections import Counter, defaultdict
import csv
import gzip
import math
import re

import numpy as np

from common import ROOT, check, freeze, save, jread
from pathlib import Path
import regrade
from beans_next.metrics._cider import Cider

HERE = ROOT / 'results'
TASK = 't2-captioning'
ORIGINAL = ROOT / 'meaning/reports/t2-captioning.csv'


def name(raw):
    part = raw.split('strongest first. ', 1)[1]
    source = re.match(r'^(.+?) -?\d+\.\d+(?:,|\.)', part).group(1)
    common = re.search(r' \(([^()]+)\)$', source)
    return source, common.group(1) if common else source


def redact(text, label):
    """Keep word count, including attached punctuation."""
    pattern = r'(?<!\w)' + re.escape(label) + r'(?!\w)'
    value = re.sub(pattern, lambda m: re.sub(r'\S+', '[hidden]', m[0]), text, flags=re.IGNORECASE)
    assert len(value.split()) == len(text.split())
    return value


def counts(text):
    fields = text.split()
    return [Counter(tuple(fields[j:j+n]) for j in range(len(fields)-n+1)) for n in (1, 2, 3, 4)]


class FixedReference:
    """Equivalent per-item calculation, using the IDF of the original corpus."""
    def __init__(self, texts):
        total = len(texts)
        df = Counter()
        for text in texts:
            for c in counts(text):
                df.update(c.keys())
        self.weights = {k: math.log(total / n) for k, n in df.items()}
        self.default = math.log(total)
        self.truth = [self.vector(t) for t in texts]

    def vector(self, text):
        grams = counts(text)
        part = [{k: v * self.weights.get(k, self.default) for k, v in g.items()} for g in grams]
        norms = [math.sqrt(sum(z*z for z in g.values())) for g in part]
        return sum(grams[1].values()), part, norms

    def score(self, idx, other):
        ng, target, tg = self.truth[idx]
        nh, hypothesis, th = other
        terms = []
        for a, b, na, nb in zip(target, hypothesis, tg, th, strict=True):
            clipped = sum(w * min(w, b.get(k, 0.)) for k, w in a.items())
            terms.append(clipped / (na * nb) if na and nb else 0.)
        return 25 * sum(terms) * math.exp(-.5 * ((ng - nh) / 6.)**2)


def exact(pred, ref):
    labels = {str(i): [s] for i, s in enumerate(ref)}
    answers = {str(i): [s] for i, s in enumerate(pred)}
    _, scores = Cider().compute_score(labels, answers)
    return np.array(scores) * 10


def interval(values, groups):
    _, idx = np.unique(groups, return_inverse=True)
    sums = np.bincount(idx, weights=values)
    sizes = np.bincount(idx)
    rng = np.random.default_rng(7043)
    out = []
    for i in range(0, 9999, 200):
        sample = rng.integers(len(sizes), size=(min(9999-i, 200), len(sizes)))
        out.extend(sums[sample].sum(1) / sizes[sample].sum(1))
    return np.quantile(out, [.025, .975]).tolist()


def analyze():
    check(HERE / 'predictions.sha256')
    with ORIGINAL.open() as f:
        stored = {r['id']: r for r in csv.DictReader(f)}
    with gzip.open(HERE / 'predictions.csv.gz', 'rt', newline='') as f:
        table = [r for r in csv.DictReader(f) if r['task'] == TASK]
    assert len(table) == len(stored) == 2999
    labels = [q['gold'] for q in table]
    model = [regrade.clean_answer(q['language']) for q in table]
    groups, words = [], []
    by_name = defaultdict(dict)
    for i, q in enumerate(table):
        row = stored[q['id']]
        assert q['recording'] == row['audio'] and regrade.clean_answer(row['glimmer']) == model[i]
        source, common = name(row['raw'])
        words.append(common)
        groups.append(source)
        by_name[source].setdefault(row['audio'], i)
    candidates, sample, eligible = [], [], []
    for i, q in enumerate(table):
        options = [j for waveform, j in by_name[groups[i]].items() if waveform != q['recording']]
        candidates.append(options)
        eligible.append(len(options) > 0)
        sample.append(model[options[0]] if options else model[i])
    eligible = np.array(eligible)
    controls = dict(original=model, name=[regrade.clean_answer(n) for n in words],
                    sentence=[regrade.clean_answer(f'The microphone picked up a {n}.') for n in words],
                    redacted=[redact(s, n) for s, n in zip(model, words, strict=True)], selected_other=sample)
    gold = FixedReference(labels)
    results = {}
    for arm, texts in controls.items():
        released = exact(texts, labels)
        vectors = [gold.vector(t) for t in texts]
        alternate = np.array([gold.score(i, v) for i, v in enumerate(vectors)])
        np.testing.assert_allclose(alternate, released, atol=1.e-9, rtol=1.e-10)
        results[arm] = released
        if arm == 'original':
            observed = next(r for r in jread(HERE / 'comparison.json')['rows'] if r['task'] == TASK)
            assert abs(released.mean() - observed['language']['value']) < 1.e-9
            expected = [np.mean([gold.score(i, vectors[j]) for j in rr]) if rr else None
                        for i, rr in enumerate(candidates)]
            results['mean_other'] = np.array(expected, float)
    base = results['original']
    selection = np.array(groups)[eligible]
    difference = (base - results['mean_other'])[eligible]
    summary = dict(n=len(base), changed=int(sum(a != b for a, b in zip(model, controls['redacted']))),
                   distinct_sources=len(by_name), eligible=int(sum(eligible)), groups=len(set(selection)),
                   pairs=sum(map(len, candidates)), interval=interval(difference, selection),
                   mean_difference=float(difference.mean()), scores={})
    for arm, vals in results.items():
        row = dict(eligible_mean=float(vals[eligible].mean()))
        if np.isfinite(vals).all():
            row.update(full_mean=float(vals.mean()), difference=float((base - vals).mean()),
                       diff_interval=interval(base - vals, groups))
        summary['scores'][arm] = row
    with (HERE / 'caption-source.csv').open('w', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['id', 'recording', 'source', 'label', 'alternatives', *results])
        for i, q in enumerate(table):
            writer.writerow([q['id'], q['recording'], groups[i], words[i], len(candidates[i]),
                             *(a[i] if np.isfinite(a[i]) else '' for a in results.values())])
    print(summary)
    save(HERE / 'caption-source.json', summary)
    freeze(HERE / 'caption-source.sha256', [HERE / s for s in
              ('caption-source.json', 'caption-source.csv', 'caption_source.py', 'predictions.sha256',
               'comparison.sha256', 'regrade.py')] + [ORIGINAL, ROOT / 'docs/caption-source.md'])


if __name__ == '__main__':
    analyze()
