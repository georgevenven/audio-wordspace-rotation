"""Paired uncertainty for the level-followup, clustered by distinct recording prefix."""
from metrics import *
from beans_next.metrics.regression import mean_absolute_error
import collections
import csv


def main():
    check(I/'level_locked.sha256');check(I/'snr_locked.sha256')
    predictions=jread(I/'level_predictions.json')
    original=jread(I/'level_scores.json')
    rows=collections.defaultdict(list);table=[]
    for r in csv.DictReader((I/'snr_scored.csv').open()):
        d={k:r[k] for k in ('task','id','audio','gold','unweighted','weighted')}
        d.update(predictions[r['id']])
        rows[r['task']].append(d);table.append(d)
    summary={}
    for task,items in rows.items():
        arms=list(items[0])[4:]
        group=[r['audio'] for r in items]
        summary[task]=s=dict(n=len(items),unique=len(set(group)))
        if task.endswith('-mcq'):
            hit={k:np.array([r[k]==r['gold'] for r in items]) for k in arms}
            s['effects']=compare(hit,'inverse_broadband',group)
        else:
            y=np.array([float(r['gold']) for r in items])
            x=np.column_stack([[float(r[k]) for r in items] for k in arms])
            e=np.abs(x-y[:,None])
            boot=boot_means(e,group)
            ref=arms.index('inverse_broadband')
            s['effects']={}
            for i,k in enumerate(arms):
                score=mean_absolute_error(x[:,i].tolist(),y.tolist())
                s['effects'][k]=dict(score=score,ci95=interval(boot[:,i]),diff=score-float(e[:,ref].mean()),
                                      diff_ci95=interval(boot[:,i]-boot[:,ref]))
        for k,score in original[task].items():assert abs(s['effects'][k]['score']-score)<1.e-9
        print(task,s['n'],s['unique'])
        for k in ['inverse_broadband','decoder_broadband','mel_broadband','unweighted']:
            print(k,{m:v for m,v in s['effects'][k].items() if m in ['right','score','ci95','diff','diff_ci95']})
    csvout(I/'level_scored.csv',table);save(I/'level_paired.json',summary)
    freeze(I/'level_scores.sha256',[Path(__file__),ROOT/'metrics.py',I/'level_locked.sha256',I/'level_scored.csv',
            I/'snr_locked.sha256',I/'snr_scored.csv',I/'level_paired.json',I/'level_scores.json',I/'level_recovery.json'])


if __name__=='__main__':main()

