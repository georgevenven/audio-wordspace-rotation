"""Measure pre-gate attention features with the same signal-processing rule as logits."""
import sys

import numpy as np

from common import ROOT,hashfile,check,freeze,save,jread
from metrics import csvout
sys.path[:0]=[str(ROOT/i) for i in ('song_attention','song_states','syllables')]
from observe import F as ATTENTION,file_for
from parse_states import parse,center,detect,unit,SONG,SOURCE,COMPLETE,bases
from assess import assess
from report import summary,paired

F=ROOT/'song_heads'
ARMS=('bare','full','random','projected','permuted')
GROUPS=('selected','matched')
PARTS=('attended','query','key')
PIVOT='bare/selected/attended/distance/ward'


def plan():
    deps=[ATTENTION/'plan.sha256',ROOT/'song_states/inputs.sha256',ROOT/'docs/song-heads.md',F/'recover.py',
          SONG/'evaluation.py',SONG/'report.py']
    for p in deps[:2]:
        check(p)
    freeze(F/'plan.sha256',deps)


def reads(c,proof):
    signals=bases(c)['full'].astype(float)
    yield 'input/unmodified/frames',signals
    yield 'input/normalized/frames',unit(signals)
    for a in ARMS:
        target=file_for(c,a)
        assert hashfile(target)==proof[c+'/'+a]['sha']
        with np.load(target) as record:
            for part in PARTS:
                data=record[part]
                assert data.shape==(2,1000,16,128)
                for i,g in enumerate(GROUPS):
                    yield '/'.join((a,g,part)),data[i].reshape(1000,-1)


def decode():
    check(F/'plan.sha256')
    check(ATTENTION/'observed.sha256')
    proof=jread(ATTENTION/'observations.json')
    outputs={}
    traces={}
    for c in COMPLETE:
        energy=detect(np.load(SOURCE/'cache'/(c+'.npy')))
        np.testing.assert_array_equal(energy,np.load(SOURCE/'timing/acoustic'/(c+'.npz'))['bounds'])
        result={}
        for path,x in reads(c,proof):
            labels,levels=parse(center(x,False),energy,False)
            traces[c+'/'+path]=np.stack([levels[t] for t in ('distance','component')]).astype('f')
            for k,v in labels.items():
                result[path+'/'+k]=v
        outputs[c]=result
        print(c,len(result),'conditions')
    save(F/'calls.json',outputs,True)
    path=F/'traces.npz'
    if path.exists():
        with np.load(path) as z:
            assert set(z.files)==set(traces)
            for k,v in traces.items():
                np.testing.assert_array_equal(z[k],v)
    else:
        np.savez(path,**traces)
    freeze(F/'calls.sha256',[F/'plan.sha256',ATTENTION/'observed.sha256',F/'calls.json',path])


def grade():
    check(F/'calls.sha256')
    check(SONG/'scores.sha256')
    source=jread(SONG/'source.json')['clips']
    reference=jread(SONG/'details.json')
    data,methods=assess(jread(F/'calls.json'),{c:r['ref'] for c,r in reference.items()},
                        {c:r['bird'] for c,r in source.items()})
    table=summary(data,methods)
    pairs={m:paired(data,PIVOT,m) for m in methods if m!=PIVOT}
    for m in methods:
        if m.endswith('distance/ward') and ('attended' in m or m.startswith(('bare','input'))):
            row=table['all'][m]
            print(m,row['total']['n_units'],[round(row['mean'][k],4) for k in
                  ('joint_f1','event_f1','f1_20','voiced_iou','vocal_ari')])
    csvout(F/'paired.csv',data)
    save(F/'scores.json',dict(groups=table,pairs=pairs))
    freeze(F/'scores.sha256',[F/'calls.sha256',SONG/'scores.sha256',F/'scores.json',F/'paired.csv'])


if __name__=='__main__':
    if 'plan' in sys.argv:
        plan()
    else:
        decode()
        grade()
