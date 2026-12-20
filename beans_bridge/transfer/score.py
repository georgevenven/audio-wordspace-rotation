from prepare import TASKS,ARMS
from common import *
from choices import answers
from metrics import *
PUBLISHED={'description':.979,'behavior':.871,'zebra':None}
def run(name):
    t=TASKS[name];rows=jread(D/(t+'.json'))
    dest=ROOT/'transfer'/name;replies={m:answers(dest/m) for m in ARMS}
    pred={m:[replies[m][r['id']]['top'].upper() for r in rows] for m in ARMS}
    freeze(dest/'locked.sha256',[dest/m/'answers.sha256' for m in ARMS]+[Path(__file__),ROOT/'metrics.py',ROOT/'bridge/fresh.py'])
    gold=letters(rows,reference(rows))
    groups=[x['paths'][0] for x in rows]
    scores=compare({m:np.array(p)==np.array(gold) for m,p in pred.items()},'neural',groups)
    for m,p in pred.items():assert abs(accuracy_official(rows,p,gold)-scores[m]['score'])<1.e-10
    report=dict(n=len(rows),clips=len(set(groups)),published=PUBLISHED[name],chance=float(np.mean([1/len(question_options(x)) for x in rows])),scores=scores)
    table=[dict(id=r['id'],audio=Path(r['paths'][0]).stem,gold=gold[i],**{k:p[i] for k,p in pred.items()}) for i,r in enumerate(rows)]
    save(dest/'scores.json',report);csvout(dest/'scored.csv',table)
    print(name,report['n'],'published',report['published'],'chance',round(report['chance'],3),{k:round(v['score'],3) for k,v in scores.items()})
if __name__=='__main__':
    for name in sys.argv[1:] or TASKS:run(name)
