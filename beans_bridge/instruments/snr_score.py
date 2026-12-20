from snr import *
from metrics import *
from choices import answers
from beans_next.metrics.regression import extract_numeric_value,mean_absolute_error
def main():
    both=[jread(I/('snr_'+s+'.json')) for s in ['blind','latent']]
    x=answers(I/'runs/snr');y=answers(I/'runs/snr_neural')
    freeze(I/'snr_locked.sha256',[Path(__file__),I/'runs/snr/answers.sha256',I/'runs/snr_neural/answers.sha256',ROOT/'metrics.py'])
    recs={};flat=[]
    for t in [MCQ,REG]:
        rows=jread(D/(t+'.json'))
        ref=reference(rows);v={};names=[]
        for r in rows:
            k=r['id'];z={**both[0][k],**both[1][k]}
            if t==MCQ:z.update(lm_meter=x[k]['top'].upper(),lm_decoder=y[k]['top'].upper())
            v[k]=z
        names=list(z);groups=[r['paths'][0] for r in rows];pred={m:[v[r['id']][m] for r in rows] for m in names}
        if t==MCQ:
            gold=letters(rows,ref)
            good={m:np.array(vs)==np.array(gold) for m,vs in pred.items()};recs[t]=compare(good,'weighted',groups)
            for k,ans in pred.items():assert abs(accuracy_official(rows,ans,gold)-recs[t][k]['score'])<1.e-10
        else:
            gold=[extract_numeric_value(v,unit='db') for v in ref]
            ae=np.column_stack([abs(np.asarray(pred[k])-gold) for k in names])
            b=boot_means(ae,groups);recs[t]={}
            for j,k in enumerate(names):
                score=mean_absolute_error(pred[k],gold)
                assert np.isfinite(ae[:,j]).all() and abs(score-ae[:,j].mean())<1.e-10
                recs[t][k]=dict(n=len(rows),coverage=1,score=score,ci95=interval(b[:,j]))
        for j,r in enumerate(rows):flat.append(dict(task=t,id=r['id'],audio=Path(r['paths'][0]).stem,gold=gold[j],**v[r['id']]))
        print(t,{m:round(r['score'],4) for m,r in recs[t].items()})
    save(I/'snr_scores.json',recs)
    csvout(I/'snr_scored.csv',flat)
if __name__=='__main__':main()
