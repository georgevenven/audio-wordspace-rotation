"""How much do row counts, metric types and the chosen comparison column change the story?"""
from comparison import R,ROOT,COLUMNS,jread,check,save,freeze
from pathlib import Path
import sys
from collections import Counter


def lookup(rows):
    return {r['task']:r for r in rows}


def breakdown(rows,arm):
    kept=[r for r in rows if r[arm] is not None]
    tallies=Counter(r[arm]['result'] for r in kept)
    assert set(tallies).issubset({'ahead','behind','tie'})
    return dict(scored=len(kept),missing=len(rows)-len(kept),ahead=tallies['ahead'],
           tie=tallies['tie'],behind=tallies['behind'])


def audit(results):
    main=[r for r in results['rows'] if r['target'] is not None]
    assert len(main)==40 and len(set(r['task'] for r in main))==40
    cohorts={'all':main,
        'same_size':[r for r in main if r['n']==r['table_n']],
        'changed_size':[r for r in main if r['n']!=r['table_n']],
        'accuracy':[r for r in main if r['metric']=='accuracy'],
        'regression':[r for r in main if r['lower']],
        't1_t4':[r for r in main if r['tier'] in (1,4)],
        't3_t4':[r for r in main if r['tier'] in (3,4)],
        't1_t4_same_size':[r for r in main if r['tier'] in (1,4) and r['n']==r['table_n']]}
    for tier in range(1,5):
        cohort=[r for r in main if r['tier']==tier]
        cohorts['tier'+str(tier)]=cohort
        cohorts['tier'+str(tier)+'_same_size']=[r for r in cohort if r['n']==r['table_n']]
    assert len(cohorts['same_size'])==33
    out={k:{col:breakdown(rows,col) for col in COLUMNS} for k,rows in cohorts.items()}
    for col in COLUMNS:
        base=results['tallies'][col]['total']
        for tag in ('ahead','behind','tie'):
            assert base.get(tag,0)==out['all'][col][tag]
    contrasts={}
    for r in main:
        left=r['language'];right=r['control']
        if not left or not right:continue
        z=(left['value']-right['value'])*(-1 if r['lower'] else 1)
        if left['method']==right['method']:
            assert abs(z)<1.e-12
        contrasts[r['task']]=dict(tier=r['tier'],metric=r['metric'],language=left['method'],control=right['method'],
            delta_in_preferred_direction=z,shared=left['method']==right['method'])
    return dict(cohorts=out,contrasts=contrasts)


def run(draft=False):
    src=ROOT/'cache/comparison-draft.json' if draft else R/'comparison.json'
    if not draft:check(R/'comparison.sha256')
    report=audit(jread(src))
    for key in ['all','same_size','changed_size','accuracy','regression']:
        print(key,{col:tuple(v[k] for k in ['ahead','tie','behind','missing'])
             for col,v in report['cohorts'][key].items()})
    if not draft:
        save(R/'fairness.json',report)
        freeze(R/'fairness.sha256',[R/'comparison.sha256',R/'fairness.json',Path(__file__)])


if __name__=='__main__':
    run('--draft' in sys.argv)
