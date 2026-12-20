"""Use one unchanged scoring rule across all continuous-state readouts."""
from pathlib import Path
import sys

import numpy as np

from common import ROOT,check,freeze,jread,save
from metrics import csvout
from read_frames import F,SONG,COMPLETE
sys.path.insert(0,str(ROOT/'syllables'))
from evaluation import evaluate
from report import summary,paired

PIVOT = 'full/words/distance/token'
OTHERS = ['random/words/distance/token','permuted/words/distance/token',
          'geometry/words/distance/token','song/latent/distance/ward',
          'full/unused/distance/token','full/words/distance/ward','full/words/component/token',
          'full_both/words/distance/token','projected/words/distance/token',
          'clock/words/distance/token','native/words/distance/token',
          'full/words/energy/ward','full/words/energy/token']


def assess(catalog,truth,birds):
    data=[]
    for clip,v in catalog.items():
        for label,units in v.items():
            row,_=evaluate(units,truth[clip])
            data.append(dict(clip=clip,arm=label,bird=birds[clip],**row,strict=None,invalid_rows=None,
                           cut=None,strict_joint=None,extended_joint=None))
    methods=list(next(iter(catalog.values())))
    assert len(data)==len(catalog)*len(methods)
    return data,methods


def main():
    check(F/'estimates.sha256')
    check(SONG/'scores.sha256')
    proof=jread(F/'readings.json')
    source=jread(SONG/'source.json')['clips']
    reference=jread(SONG/'details.json')
    all_rows=jread(F/'estimate.json')
    truth = {c:r['ref'] for c,r in reference.items()}
    birds = {c:r['bird'] for c,r in source.items()}
    data,methods=assess(all_rows,truth,birds)
    measures=summary(data,methods)
    pairs={k:paired(data,PIVOT,k) for k in OTHERS}
    for m in [PIVOT,*OTHERS]:
        d=measures['all'][m]
        print(m,d['total']['n_units'],[round(d['mean'][k],4) for k in
                           ('joint_f1','event_f1','f1_20','voiced_iou','vocal_ari')])
    tests=[v['check'] for v in proof.values() if 'check' in v]
    quality = dict(replays=len(tests),max_logit_difference=max(q['gap'] for z in tests for q in z['prefixes']),
           same=sum(q['same'] for z in tests for q in z['prefixes']),prefixes=sum(len(z['prefixes']) for z in tests),
           final_max=max(z['final_delta'] for z in tests),final_matches=sum(z['final_same'] for z in tests),
           previous_matches=sum(v.get('repeat',False) for v in proof.values()),
           previous_max=max(v.get('diff',0.) for v in proof.values()))
    print('Verification',quality)
    csvout(F/'paired.csv',data)
    save(F/'scores.json',dict(replay=quality,groups=measures,pairs=pairs))
    freeze(F/'scores.sha256',[SONG/'scores.sha256',SONG/'evaluation.py',SONG/'report.py',F/'estimates.sha256',
                              F/'scores.json',F/'paired.csv',ROOT/'metrics.py'])


if __name__=='__main__':
    main()
