"""Lock every model answer before loading human intervals. Compare against legacy and independent code."""
from collections import Counter
from itertools import product
import csv
import json
import sys

import numpy as np

from common import ROOT,H,check,save,jread,freeze,hashfile
from extract import SOURCE,F,COMPLETE,FRAME
from evaluation import interpret,retime,sources,earlier,evaluate,tests
from rotation import LAG,CONTROLS
from metrics import csvout

MEAN = ('joint_f1','event_f1','f1_20','f1_50','voiced_iou','silent_iou','voiced_agreement','ari',
        'vocal_ari','active_fraction','grid20','repeat_f1','strict_joint','extended_joint')
SUM = ('n_units','n_ref','iou_hits','joint_hits','hits20','n_types','ref_types','exact_sequence',
       'motif_claimed','motif_in_reply','motif_supported','invalid_rows','strict','cut')
ORDER = [*CONTROLS,'unroll','other','astra_codes','astra_full','astra_anchors','astra_shuffle',
         'energy_astra','energy_ward','energy_single']


def row_stats(table):
    def mean(k):
        v=[t[k] for t in table if t[k] is not None]
        return float(np.mean(v)) if v else None
    overall = {k:mean(k) for k in MEAN}
    totals = {k:sum(int(t[k]) for t in table if t[k] is not None) for k in SUM}
    return dict(clips=len(table),mean=overall,total=totals,pooled_joint=2*totals['joint_hits']/(
            totals['n_units']+totals['n_ref']))


def paired(block,method,against):
    left={z['clip']:z for z in block if z['arm']==method}
    right={z['clip']:z for z in block if z['arm']==against}
    assert left.keys()==right.keys()
    birds=sorted({z['bird'] for z in left.values()})
    groups=np.array([birds.index(z['bird']) for z in left.values()])
    d=np.array([l['joint_f1']-right[c]['joint_f1'] for c,l in left.items()])
    signs = np.array(list(product((-1,1),repeat=len(birds))))
    tests = signs@np.bincount(groups,weights=d)
    drop=[float(d[groups!=i].mean()) for i in range(len(birds))]
    return dict(mean=float(d.mean()),wins=int(sum(d>0)),losses=int(sum(d<0)),
                ties=int(sum(d==0)),removed_one_bird=[min(drop),max(drop)],
                sign_fraction=float(np.mean(abs(tests)>=abs(d.sum())-1e-10)))


def summary(table,methods=ORDER):
    result={}
    for tag,k in [('all',''),('zebra','Z'),('bengalese','B'),('canary','C')]:
        group = [v for v in table if v['clip'].startswith(k)]
        if not group or tag=='all' and len({v['clip'] for v in group})!=12:
            continue
        result[tag]={a:row_stats([r for r in group if r['arm']==a]) for a in methods}
    return result


def gather(clips,answers,ref,prior,graph,legacy):
    for c in clips:
        truth=ref[c]['ref']
        bird=ref[c]['record']['bird']
        old=earlier(c,ref,prior,graph)
        for arm in ORDER:
            prediction=None
            motif=bad=extended=None
            if arm in old:
                units=old[arm]['units']
            else:
                if arm=='other':
                    source=c[0]+str(int(c[-1])%4+1)
                    prediction=answers[source,'full']
                else:
                    prediction=answers[c,'delayed' if arm=='unroll' else arm]
                units,motif,bad=interpret(prediction['answer'])
                extended=interpret(prediction['answer'],True)[0]
                if arm=='unroll':
                    units,extended=[retime(z,LAG*5) for z in (units,extended)]
            row,matched=evaluate(units,truth,motif,legacy)
            if arm in old:
                for key in ('joint_f1','event_f1','f1_20','f1_50','voiced_iou','joint_hits','n_units'):
                    assert np.isclose(row[key],old[arm]['metrics'][key]),(c,arm,key)
                fmt=dict(strict=None,invalid_rows=None,cut=None,extended_joint=None,strict_joint=None,reply=None)
            else:
                strict=bool(not bad and prediction['ended'])
                extra=evaluate(extended,truth)[0]['joint_f1']
                fmt=dict(strict=strict,invalid_rows=len(bad),cut=not prediction['ended'],extended_joint=extra,
                         strict_joint=row['joint_f1'] if strict else 0.,reply=H(prediction['answer']))
            meta=dict(clip=c,bird=bird,arm=arm)
            detail=dict(units=units,motif=motif,bad=bad,**matched)
            yield {**meta,**row,**fmt},detail


def main(zebra_only):
    tests()
    prefix='Z-' if zebra_only else ''
    check(F/(prefix+'outputs.sha256'))
    clips = COMPLETE[:4] if zebra_only else COMPLETE
    sets = 'Z' if zebra_only else 'ZBC'
    replies = {}
    planned = jread(F/'turns.json')
    for group in sets:
        for r in jread(F/(group+'-outputs.json')):
            assert (r['clip'],r['arm']) not in replies and r['clip'].startswith(group)
            assert r['sha']==planned[r['clip']+'/'+r['arm']]['sha']
            replies[r['clip'],r['arm']]=r
    if not zebra_only:
        assert list(replies.values())==list(map(json.loads,(F/'outputs.jsonl').read_text().splitlines()))
    assert len(replies)==len(clips)*len(CONTROLS)
    legacy,ref,prior,graph=sources()
    table=[]
    details={c:dict(ref=ref[c]['ref'],methods={}) for c in clips}
    for row,proof in gather(clips,replies,ref,prior,graph,legacy):
        table.append(row)
        details[row['clip']]['methods'][row['arm']]=proof
    summaries=summary(table)
    overall=summaries['zebra' if zebra_only else 'all']
    for a,m in overall.items():
        d=m['mean']
        print(a,m['total']['n_units'],m['total']['joint_hits'],{k:round(d[k],3) for k in
               ('joint_f1','event_f1','f1_20','voiced_iou','vocal_ari','strict_joint','extended_joint')
               if d[k] is not None})
    if not zebra_only:
        assert overall['full']['total']['n_ref']==401
        assert [round(overall[a]['mean']['joint_f1'],3) for a in ('astra_codes','astra_full','energy_astra')]==[.540,.593,.743]
    paired_checks={k:paired(table,'full',k) for k in ORDER if k!='full'}
    distinct={arm:len({r['reply'] for r in table if r['arm']==arm}) for arm in CONTROLS}
    proof=dict(release=hashfile(SOURCE/'results.sha256'),scorer=hashfile(SOURCE/'score.py'),
               original=hashfile(SOURCE/'details.json'),timing=hashfile(SOURCE/'timing/details.json'),
               graph=hashfile(SOURCE/'neighbors/details.json'))
    scores=dict(groups=summaries,against=paired_checks,distinct=distinct,previous=proof)
    paths=[F/(prefix+k) for k in ('scores.json','paired.csv','details.json')]
    save(paths[0],scores)
    csvout(paths[1],table)
    save(paths[2],details,True)
    freeze(F/(prefix+'scores.sha256'),[*paths,F/'evaluation.py',F/'report.py',F/(prefix+'outputs.sha256'),
       ROOT/'metrics.py',F/'rotation.py'])


if __name__=='__main__':
    main('zebra' in sys.argv)
