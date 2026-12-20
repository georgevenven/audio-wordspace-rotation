"""Compare the frozen vocabulary controls with the unchanged primary transcripts."""
from collections import defaultdict

import numpy as np

from control import (F, PILOT, NEW, FIRST, COMPLETE, MEAN_ARMS, FRAME_ARMS, ROOT, ARMS, H, jread, check,
                     save, freeze, saved, signals, free_decision, group_decision)
from questions import dataset, positions
from scores import judge
from summaries import aggregate, compare, pair
from metrics import csvout


def examples():
    source = jread(PILOT/'source.json')['clips']
    annotations = jread(PILOT/'details.json')
    words = saved(PILOT/'outputs.jsonl')
    sounds = saved(FIRST/'outputs.jsonl')
    metadata = {}
    peers = {}
    refs = {}
    for c in COMPLETE:
        times = signals(c)[3]
        a = sounds[c,'swapped']
        restore = positions(c,len(times),'primary').tolist()
        peers[c] = dict(bare=free_decision(words[c,'bare']), full=free_decision(words[c,'full']),
                        primary=group_decision(a,times,restore), printed=group_decision(a,times,list(range(len(times)))))
        refs[c] = dict(ref=annotations[c]['ref'],overlaps=0)
        metadata[c] = source[c]
    return refs, metadata, peers


def validation():
    refs = jread(NEW/'reference.json')['clips']
    previous = jread(NEW/'calls.json')
    peers = {c:{k:r[k] for k in ('bare','full','primary','printed')} for c,r in previous.items()}
    return refs, dataset(), peers


def grade(phase, references, information, peers, extra):
    entries = []
    by_key = defaultdict(list)
    for c, ref in references.items():
        for arm, item in {**peers[c], **extra[c]}.items():
            row = judge(arm,item,ref)
            row.update(phase=phase,clip=c,method=arm,bird=information[c]['bird'],
                       species=information[c]['dataset'],
                       coverage=len(item['units'])/max(1,item['proposals']))
            by_key[arm].append(row)
            entries.append(row)
    summary = {}
    for k, seq in by_key.items():
        values = aggregate(seq)
        values['coverage'] = float(np.mean([r['coverage'] for r in seq]))
        values['by_species'] = {name:float(np.mean([r['joint_f1'] for r in seq if r['species']==name]))
                                for name in ('zf','bf','canary')}
        summary[k] = values
    tests = [('primary',k) for k in MEAN_ARMS] + [
        ('bare','bare_token'),('full','clock_token'),('full','clock_scaled'),
        ('scaled','token'),('span','remainder'),('primary','printed')]+[(k,k+'_printed') for k in MEAN_ARMS]
    comparisons = {}
    for metric in ('joint_f1','strict_joint','ari','coverage'):
        lookup = {name:{r['clip']:r[metric] for r in rows} for name, rows in by_key.items()}
        comparisons[metric] = {a+'-'+b:compare(pair(lookup[a],lookup[b]),information) for a,b in tests}
    return entries,dict(groups=summary,tests=comparisons)


def main():
    deps = [F/'estimates.sha256',NEW/'grade-audit.sha256',PILOT/'scores.sha256',FIRST/'scores.sha256']
    for p in deps:
        check(p)
    extras = jread(F/'estimates.json')
    tables = []
    results = {}
    for phase, source in [('development', examples), ('validation',validation)]:
        rows, summary = grade(phase,*source(), extras)
        methods = summary['groups']
        if phase=='development':
            assert np.isclose(methods['primary']['means']['joint_f1'],.547,atol=.001)
        else:
            repeated = {(r['clip'],r['method']):r for r in jread(NEW/'grades.json')}
            for r in rows:
                if r['method'] in ['bare','full','primary','printed']:
                    assert r['joint_f1']==repeated[r['clip'],r['method']]['joint_f1']
        print(phase, {k:round(g['means']['joint_f1'],4) for k,g in methods.items()})
        print(phase, summary['tests']['joint_f1']['primary-scaled'])
        transcript = saved(F/'responses.jsonl')
        cases = [r['clip'] for r in rows if r['method']=='primary']
        for before,after in [('scaled','bank'),('scaled','token'),('clock_token','clock_scaled')]:
            same = [c for c in cases if transcript[c,before]['sha']==transcript[c,after]['sha']]
            answers = [c for c in same if transcript[c,before]['tokens']==transcript[c,after]['tokens']]
            summary.setdefault('replays',{})[before+'-'+after] = dict(inputs=len(same),outputs=len(answers))
        results[phase] = summary
        tables.extend(rows)
    p,q = F/'summary.json', F/'graded.csv'
    save(p,results)
    csvout(q,tables)
    freeze(F/'scores.sha256', [*deps,p,q])


if __name__=='__main__':
    main()
