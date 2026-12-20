"""Use the public all-item mean absolute error. Place semantic and non-language routes side by side."""
from choose import *
from choices import answers
from metrics import reference,csvout,interval,boot_means
from beans_next.metrics.regression import mean_absolute_error,extract_numeric_value
from scipy.stats import spearmanr
import numpy as np


def lock():
    check(G/'readings.sha256')
    check(ROOT/'pitch/locked.sha256')
    responses=answers(G/'question')
    values=jread(G/'options.json')
    pred=jread(G/'direct.json')
    assert len(pred)==2656 and len(responses)==5312
    for k,entry in pred.items():
        for mode in ['hidden','mixed']:
            name=k+'-'+mode
            entry['lm_'+mode]=values[name][responses[name]['top']]
    full={}
    primary=jread(ROOT/'pitch/blind.json')
    check(ROOT/'anchors/readings.sha256')
    earlier=jread(ROOT/'anchors/readings.json')
    for t in F0:
        for r in jread(D/(t+'.json')):
            k=Path(r['paths'][0]).stem
            a=primary[r['id']]
            full[r['id']]=dict(**pred[k],earlier_tone=round(earlier[k]['pure']['estimate']/10)*10,
                initial=a['tracked'],prior_lm=a['glimmer'],native=a['native'])
    assert len(full)==2657
    save(G/'blind.json',full,True)
    freeze(G/'blind.sha256',[G/'question/answers.sha256',G/'question/inputs.sha256',G/'readings.sha256',
           G/'blind.json',ROOT/'pitch/locked.sha256',ROOT/'anchors/readings.sha256',Path(__file__),ROOT/'metrics.py'])
    return full


def summarize(y,table,groups):
    keys=list(table[0]);result={}
    pred=np.asarray([[r[k] for k in keys] for r in table],float)
    err=abs(pred-y[:,None])
    assert np.isfinite(err).all()
    stats=boot_means(err,groups,n=5000)
    flat=float(np.median(y))
    for j,key in enumerate(keys):
        raw=mean_absolute_error(pred[:,j].tolist(),y.tolist())
        assert abs(raw-np.mean(err[:,j]))<1.e-7
        result[key]=dict(n=len(y),score=float(raw),ci95=interval(stats[:,j]),median=float(np.median(err[:,j])),
            rho=float(spearmanr(pred[:,j],y).statistic),large=int(np.sum(err[:,j]>2000)),coverage=1.,
            comparisons={a:dict(diff=float(np.mean(err[:,j]-err[:,keys.index(a)])),
                ci95=interval(stats[:,j]-stats[:,keys.index(a)])) for a in
                    ['earlier_tone','initial','prior_lm','displacement','hidden_rule','mixed_rule']})
    return dict(n=len(y),queries=len(set(groups)),methods=result,
            post_hoc_median=flat,post_hoc_constant_mae=float(abs(y-flat).mean()))


def main():
    pred=lock()
    report={};items=[]
    for t in F0:
        rows=jread(D/(t+'.json'))
        y=np.array([extract_numeric_value(x,unit='Hz') for x in reference(rows)],float)
        groups=[Path(r['paths'][0]).stem for r in rows]
        table=[pred[r['id']] for r in rows]
        report[t]=summarize(y,table,groups)
        print(t,'MAE',{k:round(v['score'],1) for k,v in report[t]['methods'].items()},'constant',round(report[t]['post_hoc_constant_mae'],1))
        for r,h,gold,d in zip(rows,groups,y,table,strict=True):
            items.append(dict(task=t,id=r['id'],group=h,gold=float(gold),**d))
    csvout(G/'scored.csv',items)
    save(G/'scores.json',report)
    freeze(G/'scores.sha256',[G/'scores.json',G/'scored.csv',G/'blind.sha256'])


if __name__=='__main__':main()
