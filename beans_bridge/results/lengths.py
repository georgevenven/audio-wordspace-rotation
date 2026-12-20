"""Separate the exact length penalty from lexical overlap on fixed responses."""
from common import *
import regrade
import csv,gzip,sys
from beans_next.metrics._cider import Cider
import numpy as np

R=ROOT/'results'
TASKS=['t1-caption','t2-captioning','t3-structural-captioning']


def stats(v):
    return dict(zip(['minimum','p25','median','p75','maximum'],np.quantile(v,[0,.25,.5,.75,1]).tolist()))


def evaluate(pred,gold):
    prediction={str(i):[s] for i,s in enumerate(pred)}
    labels={str(i):[s] for i,s in enumerate(gold)}
    official_independent=float(regrade.cider_corpus_mean_normalized(pred,gold))*100
    outputs={}
    for key,sigma in [('released',6.),('unpenalized',np.inf)]:
        mean,values=Cider(sigma=sigma).compute_score(labels,prediction)
        outputs[key]=np.asarray(values)*10.
        np.testing.assert_allclose(outputs[key].mean(),10.*float(mean),atol=1.e-10)
    lp=np.array([len(s.split()) for s in pred])
    lt=np.array([len(s.split()) for s in gold])
    penalty=np.exp(-(np.maximum(lp-1,0)-np.maximum(lt-1,0))**2/(2*6.**2))
    np.testing.assert_allclose(outputs['released'],outputs['unpenalized']*penalty,rtol=1.e-10,atol=1.e-10)
    assert abs(outputs['released'].mean()-official_independent)<1.e-10
    return dict(released=official_independent,unpenalized=float(outputs['unpenalized'].mean()),
       recorded_words=stats(lp),reference_words=stats(lt),penalty=stats(penalty),
       factor_under_one_percent=int((penalty<.01).sum()),no_overlap=int((outputs['unpenalized']==0).sum()))


def analyze(rows):
    fields=[r['recording'] for r in rows]
    choices=np.random.default_rng(42349)
    for _ in range(10000):
        order=choices.permutation(len(rows))
        if not any(fields[j]==fields[i] for i,j in enumerate(order)):break
    else:raise RuntimeError('Could not generate a fixed mismatched permutation.')
    results={}
    gold=[v['gold'] for v in rows]
    for key in ['language','control']:
        clean=[regrade.clean_answer(v[key]) for v in rows]
        matched=evaluate(clean,gold)
        wrong=evaluate([clean[j] for j in order],gold)
        results[key]=dict(paired=matched,unpaired=wrong)
        print(key,'lengths',matched['recorded_words']['median'],matched['reference_words']['median'],
              'weight under .01',matched['factor_under_one_percent'],'of',len(rows),
              'official and infinite',*[round(s[k],5) for s in [matched,wrong] for k in ('released','unpenalized')])
    return results


def main():
    report={}
    check(R/'predictions.sha256')
    with gzip.open(R/'predictions.csv.gz','rt',newline='') as f:
        data=[r for r in csv.DictReader(f) if r['task'] in TASKS]
    original={r['task']:r for r in jread(R/'comparison.json')['rows']}
    for t in TASKS:
        print(t)
        report[t]=analyze([r for r in data if r['task']==t])
        for key,item in report[t].items():
            assert abs(item['paired']['released']-original[t][key]['value'])<1.e-9
    save(R/'caption-lengths.json',report)
    freeze(R/'caption-lengths.sha256',[Path(__file__),R/'caption-lengths.json',R/'predictions.sha256',
                                    ROOT/'docs/captions.md'])


if __name__=='__main__':
    if 'test' in sys.argv:
        for t,folder,control in [(TASKS[0],'meaning','raw'),(TASKS[-1],'scenes','rule')]:
            with (ROOT/folder/'reports'/(t+'.csv')).open() as f:
                analyze([dict(language=r['glimmer'],control=r[control],gold=r['gold'],recording=r['audio'])
                       for r in csv.DictReader(f)])
    else:main()
