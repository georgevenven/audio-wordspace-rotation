"""Exploratory unlabeled calibration on the known balanced samples."""
from pathlib import Path
import csv,sys,json
import numpy as np
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from perch_score import BASE,embed,TASKS

def upper(arr):
    assert len(arr)==200
    order=np.argsort(-arr,kind='stable')
    y=np.zeros(len(arr),int)
    y[order[:len(arr)//2]]=1
    return y

def make():
    rows=json.loads((ROOT/'perch_predictions.json').read_text())
    clap=json.loads((ROOT/'predictions.json').read_text())
    c={r['id']:r for r in clap}
    train=embed('pilot');test=embed('transfer')
    silent=np.load(BASE/'vectors.npz')['silent']
    result=[]
    for t in TASKS:
        for stage in ['pilot','transfer']:
            sub=[r for r in rows if r['task']==t and r['panel']==stage]
            prob=np.array([r['target_mass'] for r in sub])
            margin=np.array([c[r['id']]['score'] for r in sub])
            alt={'balanced':upper(prob),'clap_balanced':upper(margin),'mean_rank':upper(rankdata(prob)+rankdata(margin))}
            if stage=='pilot':
                cutoff=np.median(prob)
                bank_labels=np.array([c[r['id']]['clap'] for r in rows[:400]])
                bank=[i for i,r in enumerate(rows[:400]) if r['task']==t and not silent[i]]
            else:
                q=[i for i,r in enumerate(rows[400:]) if r['task']==t]
                top=np.argsort(-(test[q]@train[bank].T),axis=1)[:,:7]
                alt['bank_cutoff']=prob>cutoff
                alt['clap_knn']=(bank_labels[bank][top].mean(1)>.5)
            for i,r in enumerate(sub):
                result.append(dict(id=r['id'],task=t,panel=stage,**{k:int(v[i]) for k,v in alt.items()}))
    (ROOT/'rank_predictions.json').write_text(json.dumps(result,indent=1)+'\n')

def evaluate():
    rows=json.loads((ROOT/'rank_predictions.json').read_text())
    gold={r['id']:int(r['gold']) for d in [BASE,BASE/'transfer'] for r in csv.DictReader((d/'predictions.csv').open())}
    summary={}
    for stage in ['pilot','transfer']:
        summary[stage]={}
        for t in TASKS:
            sub=[r for r in rows if r['panel']==stage and r['task']==t]
            y=np.array([gold[r['id']] for r in sub])
            vals={}
            for k in list(sub[0])[3:]:
                a=np.array([r[k] for r in sub])
                vals[k]=dict(hits=int(sum(y==a)),tp=int(sum(y*a)),tn=int(sum((1-y)*(1-a))))
            print(stage,t,vals)
            summary[stage][t]=vals
    (ROOT/'rank_scores.json').write_text(json.dumps(summary,indent=1)+'\n')
if __name__=='__main__':make();evaluate()
