"""Integration test for the two-stage analysis using synthetic letters and no annotations."""
import contextlib
import io
from pathlib import Path
import tempfile
import shutil

from common import ROOT, jread, save, check, freeze
import read as task

def simulate(base):
    for name in ('F', 'NEW', 'INTERNAL','THIRDS'):
        location = base / name
        location.mkdir()
        setattr(task, name, location)
    for src, folder in [('new_songs/prompts.json', task.NEW), ('song_thirds/plan.json', task.THIRDS)]:
        shutil.copy(ROOT / src, folder)
    plans = jread(task.THIRDS/'plan.json')
    order = jread(task.NEW/'prompts.json')
    meta = task.dataset()
    grades, answers, summaries, three, truth = [], {}, {}, {}, {}
    for c in meta:
        table = plans[c]
        times = table['times']
        counts = len(times)
        letters = ['ABC'[i % 3] for i in range(counts)]
        group = lambda labels: dict(units=[v for v in task.fill(times, labels) if v[2] is not None], labels=labels)
        correct = group(letters)
        incomplete = group([s if i%4 else None for i,s in enumerate(letters)])
        shuffled = group([letters[i] for i in order[c]['primary']['order']])
        assert order[c]['primary']['order'] == table['order']
        p = {k:correct for k in ('ward','primary','control','honest','repeat','alternative')}
        p['repeat'] = incomplete
        p['printed'] = shuffled
        p.update({k:dict(units=[]) for k in task.TIMING_FREE})
        answers[c] = p
        summaries[c] = {'input/ward_three': correct['units']}
        three[c] = dict(ordered=correct, printed=shuffled)
        truth[c] = dict(ref=correct['units'], overlaps=0)
        for k, obj in p.items():
            info = task.judge(k, dict(units=obj['units'], proposals=len(obj['units']),
                                     bad=[], ended=True), truth[c])
            grades.append(dict(clip=c, method=k, joint_f1=info['joint_f1']))
    for path, data, name in [(task.NEW/'calls.json', answers, 'calls'),
                             (task.THIRDS/'decisions.json', three, 'decisions'),
                             (task.INTERNAL/'units.json', summaries, 'units')]:
        save(path, data, True)
        freeze(path.parent / (name+'.sha256'), [path])
    freeze(task.F/'plan.sha256', [ROOT/'song_motifs/read.py'])
    task.predict()
    save(task.NEW/'reference.json', dict(clips=truth), True)
    save(task.NEW/'grades.json', grades, True)
    freeze(task.NEW/'grade-audit.sha256', [task.NEW/'grades.json',task.NEW/'reference.json'])
    with contextlib.redirect_stdout(io.StringIO()):
        task.report()
    check(task.F/'results.sha256')
    summary = jread(task.F/'summary.json')
    assert summary['joint']['methods']['primary']['clip_mean'] == 1
    assert summary['joint']['methods']['medoid']['clip_mean'] == 1
    assert summary['phrases']['three']['methods']['primary']['pooled'] == 1
    assert summary['phrases']['three']['methods']['row_order']['pooled'] < 1
    print('Passed all synthetic analysis checks on 90 unlabeled timing sets.')

if __name__ == '__main__':
    task.tests()
    with tempfile.TemporaryDirectory(prefix='testmotif-',dir=ROOT/'cache') as name:
        simulate(Path(name))
