"""Exploratory simple readouts identified after the scored pilot. No human labels in the rules."""
import sys,json,re,csv
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from score import responses,score_binary
from batches import CODES,TASKS

def attr(profile):
    found=re.match(r'([a-z ]+) (\d+)/',profile)
    return (found[1],int(found[2])) if found else ('silence',0)

def inputs(folder):
    rows=json.loads((folder/'manifest.json').read_text())
    profiles=json.loads((folder/'cards.json').read_text())
    assert [r['id'] for r in rows]==[r['id'] for r in profiles]
    return [(r['task'],r['id'],*attr(p['neural'])) for r,p in zip(rows,profiles)]

def predict():
    train=inputs(ROOT)
    y=responses(CODES['neural'])
    votes=defaultdict(Counter)
    for (task,key,family,frequency),p in zip(train,y,strict=True):
        if family!='silence':
            votes[(task,'family',family)][int(p)]+=1
            votes[(task,'frequency',frequency)][int(p)]+=1
    out=[]
    for task,k,s,hz in inputs(ROOT/'transfer'):
        def vote(name,value):
            c=votes[(task,name,value)]
            return int(c[1]>c[0])
        out.append(dict(task=task,id=k,family=s,hz=hz,
                    rule=int(s=='varied notes' if task==TASKS[0] else 0<hz<5400),
                    family_majority=vote('family',s),frequency_majority=vote('frequency',hz)))
    return out

def evaluate():
    out=predict()
    gold={r['id']:int(r['gold']) for r in csv.DictReader((ROOT/'transfer/predictions.csv').open())}
    assert set(r['id'] for r in out)==set(gold)
    summary={}
    for task in TASKS:
        rows=[r for r in out if r['task']==task]
        y=np.array([gold[r['id']] for r in rows])
        summary[task]={k:score_binary(y,np.array([r[k] for r in rows])) for k in ['rule','family_majority','frequency_majority']}
        print(task,[(k,v['hits'],v['TP'],v['TN']) for k,v in summary[task].items()])
    (ROOT/'transfer/rules.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (ROOT/'transfer/rules.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
if __name__=='__main__':evaluate()
