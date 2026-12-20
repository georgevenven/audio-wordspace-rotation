"""Aggregate diagnostic scores and export the masked-channel experiment for local rechecking."""
import csv
import numpy as np
from grade import prepare, paired
from check64 import GROUPS, inspect
from common import LABELS, check, freeze, jread, save
from build import HERE


def write(name, rows):
    with (HERE / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    check(HERE / 'sixty-predictions.sha256')
    check(HERE / 'sixty-plan.sha256')
    check(HERE / 'sixty-revision.sha256')
    _, cases = prepare()
    metadata = jread(HERE / 'sixty_conditions.json')
    names = metadata['fields']
    original = jread(HERE / 'sixty_four.json')
    recording = {s: i for i, s in enumerate(jread(HERE / 'design.json')['stems'])}
    idx = np.array([recording[q['audio']] for q in cases])
    tasks = np.array([LABELS.index(q['task']) for q in cases])
    truth = np.array([int(q['gold']) for q in cases])
    with np.load(HERE / 'sixty_answers.npz', allow_pickle=False) as f:
        labels = f['mapping']
        flags = f['flags'][idx, :, tasks]
    assert flags.shape == (len(cases), len(names))
    by_task = np.stack([(flags == truth[:, None])[tasks == k].mean(0) for k in range(4)])
    rates = by_task.mean(0)
    select = [*range(6), len(names) - 2, len(names) - 1]
    summary = {names[ix]: dict(mean=float(rates[ix]), by_group=by_task[:, ix].tolist()) for ix in select}
    uncertainty = paired({names[ix]: flags[:, ix] == truth for ix in select}, tasks, idx)
    for ix in select:
        assert abs(uncertainty[names[ix]]['score'] - rates[ix]) < 1.e-12
    anchors = []
    for j, d in enumerate(original):
        i = names.index(f'missing_{j}')
        g = metadata['registry'][j]
        sid = d['index']
        anchors.append(dict(channel=sid, name=d['name'], assigned=GROUPS[labels[sid]],
                            anchor=GROUPS[metadata['anchors'][j]] if metadata['anchors'][j] < 4 else 'unused',
                            registry=GROUPS[g] if g < 4 else 'Other',
                            changed_channels=metadata['changed_channels'][j],
                            mean_without=float(rates[i]), original_minus_without=float(rates[0] - rates[i])))
    perm = rates[[i for i, k in enumerate(names) if k.startswith('shuffle_')]]
    assert len(perm) == 255
    diagnostics = dict(perm_mean=float(perm.mean()), perm_min=float(perm.min()), perm_max=float(perm.max()),
                       perm_ge=int(np.sum(perm >= rates[0])), proportion=float((1 + np.sum(perm >= rates[0])) / 256),
                       registered_correct=sum(d['anchor'] == d['registry'] for d in anchors))
    print('Original and controls', summary)
    print('Diagnostics', diagnostics)
    write('episodes.csv', [dict(id=q['id'], group=GROUPS[t], audio=q['audio'], gold=int(q['gold']))
                           for q, t in zip(cases, tasks, strict=True)])
    write('anchors.csv', anchors)
    save(HERE / 'sixty_metrics.json', dict(rates=summary, interval=uncertainty, diagnostics=diagnostics,
                                          all_macro=rates.tolist()))
    np.savez_compressed(HERE / 'sixty_results.npz', predictions=flags, map=labels)
    inspect()
    freeze(HERE / 'sixty-grades.sha256', [HERE / p for p in ('sixty_results.npz', 'sixty-predictions.sha256',
            'episodes.csv', 'anchors.csv', 'sixty_metrics.json', 'walk-results.sha256')])


if __name__ == '__main__':
    run()
