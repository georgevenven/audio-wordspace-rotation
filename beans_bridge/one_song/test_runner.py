"""Check the local single-song runner against every fixed development input."""
from argparse import Namespace
from pathlib import Path
import sys
import tempfile

from annotate import (COMPLETE, ROOT, PILOT, KINDS, H, jread, prepare, load, replay,
                      analyze, audacity)


def examples():
    frame = jread(PILOT / 'turns.json')
    group = jread(ROOT/'song_groups/design.json')['turns']
    sequence = jread(ROOT/'song_thirds/plan.json')
    can_replay = (ROOT/'song_thirds/turns.sha256').is_file()
    checked = written = 0
    with tempfile.TemporaryDirectory(dir=ROOT/'cache') as tmp:
        for c in COMPLETE:
            a = Namespace(example=c, views=KINDS)
            spec, frames = load(a)
            geometry, times, packed = prepare(a, spec, frames)
            targets = dict(bare=frame[c+'/bare'], clock=frame[c+'/full'], random=frame[c+'/random'],
                           group=group[c+'/swapped'], thirds=sequence[c]['arms']['ordered'])
            for key, (x, limit, info) in packed.items():
                assert H(x.tobytes()) == info['sha'] == targets[key]['sha']
                checked += 1
                if key == 'thirds' and not can_replay:
                    continue
                y = replay(c, key, info['sha'])
                s = analyze(key, y, times, info['order'])
                path = Path(tmp)/(c+'-'+key+'.txt')
                audacity(path, s['units'], 385)
                lines = path.read_text().splitlines()
                for line, (start, end, label) in zip(lines, s['units'], strict=True):
                    first, last, name = line.split('\t')
                    assert round(float(first)*1000) == 385+start
                    assert round(float(last)*1000) == 385+end
                    assert name == label
                written += 1
            print(c, checked, 'inputs and', written, 'transcripts, error', geometry['max_recovery'])
    assert checked == 60 and written == (60 if can_replay else 48)


def regeneration(directory, original):
    report = jread(Path(directory)/'experiment.json')
    assert report['mode'] == 'live'
    for key, record in report['views'].items():
        if key == 'group' and report['source'] != original:
            continue
        prior = replay(original, key, record['sha'])
        assert record['reply']['answer'] == prior['answer']
        assert record['reply']['tokens'] == prior['tokens']
        assert record['reply']['ended'] == prior['ended']
        print('Identical tokens from a new live pass', key, len(prior['tokens']))


if __name__ == '__main__':
    if len(sys.argv) == 3:
        regeneration(*sys.argv[1:])
    else:
        examples()
