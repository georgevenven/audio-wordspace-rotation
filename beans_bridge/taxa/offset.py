"""Use only the balanced, artificial pilot margins to estimate a label offset."""
import csv
import sys
import numpy as np
from scipy.stats import rankdata
from layout import ROOT, HOME, PRIOR, check, freeze, jread, save, question_bank
from ask import load
sys.path.insert(0,str(ROOT/'sparse'))
from grade import paired


def calibration():
    controls = load(HOME/'artificial.jsonl')
    cfg = jread(HOME/'choice.json')
    info = {}
    for name in ['one','four']:
        values = {key:np.subtract(r['logits'][1],r['logits'][0])
                  for (c,*rest),r in controls.items() if c==cfg[name] for key in [tuple(rest)]}
        assert len(values)==128
        table = np.array([[values[k,j] for j in range(4)] for k in sorted({s for s,i in values})])
        assert table.shape==(32,4) and np.all(table.std(0)>0)
        info[name] = dict(cfg=cfg[name],mean=table.mean(0).tolist(),sd=table.std(0).tolist())
    return info


def auc(score,y):
    n1 = y.sum()
    n0 = len(y)-n1
    return float((rankdata(score)[y].sum()-n1*(n1+1)/2)/(n0*n1))


def test(cal):
    messages = load(HOME/'responses.jsonl')
    masses = jread(HOME/'probabilities.json')
    _,by_stem = question_bank()
    reverse = {uid:stem for stem,clauses in by_stem.items() for task in clauses.values() for uid in task}
    with (HOME/'individual.csv').open() as f:
        rows = list(csv.DictReader(f))
    def col(k):
        return np.array([int(r[k]) for r in rows])
    y,task,source = col('gold').astype(bool),col('group'),col('source')
    values = np.asarray([masses[reverse[r['uid']]] for r in rows])
    ith = np.arange(len(rows))
    acoustic = values[ith,task]-PRIOR[task]
    np.testing.assert_array_equal(acoustic>0,col('arithmetic'))
    other = (task-1)%4
    changed = values[ith,other]>PRIOR[other]
    arms = {}
    normalized = {}
    for name in ['four','one','moved']:
        cfg = cal['one' if name=='one' else 'four']
        z = np.array([messages[r['uid'],name]['logits'] for r in rows])
        difference = z[:,1]-z[:,0]
        np.testing.assert_array_equal(difference>0,col(name))
        arms[name] = difference
        arms[name+'_center'] = difference-np.array(cfg['mean'])[task]
        normalized[name] = arms[name+'_center']/np.array(cfg['sd'])[task]
    arms['average'] = (arms['one']+arms['four'])/2
    arms['combination'] = (normalized['one']+normalized['four'])/2
    arms['arithmetic'] = acoustic
    assert all(np.isfinite(x).all() for x in arms.values())
    guesses = {name:x>0 for name,x in arms.items()}
    good = {'four_center':guesses['four_center']==y}
    good.update({name:x==y for name,x in guesses.items()})
    summary = paired(good,task,source)
    prev = jread(HOME/'scores.json')['individual']
    for name in ['four','one','moved','arithmetic']:
        assert summary[name]['score']==prev[name]['score']
    for name,metrics in summary.items():
        p = guesses[name]
        data = []
        for i in range(4):
            g = task==i
            data.append(dict(group=i,n=int(g.sum()),positive=int(y[g].sum()),
                 false_positives=int((p[g] & ~y[g]).sum()),false_negatives=int((~p[g] & y[g]).sum()),
                 auc=auc(arms[name][g],y[g]),score=float(good[name][g].mean()),
                 same_as_acoustic=float((p[g]==guesses['arithmetic'][g]).mean()),
                 same_as_shift=float((p[g]==changed[g]).mean())))
        metrics.update(groups=data,correct=int(good[name].sum()),
                       fixes=int(np.sum(good[name] & ~good['four'])),
                       spoils=int(np.sum(~good[name] & good['four'])))
        print(name,round(100*metrics['score'],3),[round(100*s['score'],2) for s in data],
              'changed channel agreement',round(np.mean([s['same_as_shift'] for s in data]),3))
    for name in ['four','one','moved']:
        assert [x['auc'] for x in summary[name]['groups']]==[x['auc'] for x in summary[name+'_center']['groups']]
    return summary


def main():
    lock = HOME/'offset-plan.sha256'
    if 'plan' in sys.argv:
        check(HOME/'scores.sha256')
        save(HOME/'artificial-offset.json',calibration())
        freeze(lock,[HOME/'scores.sha256',HOME/'artificial-offset.json',HOME/'offset.py',
                     ROOT/'sparse/grade.py',ROOT/'docs/presence-offset.md'])
        return
    check(lock)
    info = calibration()
    assert info==jread(HOME/'artificial-offset.json')
    result = test(info)
    save(HOME/'offset.json',result)
    freeze(HOME/'offset.sha256',[lock,HOME/'offset.json'])


if __name__=='__main__':
    main()
