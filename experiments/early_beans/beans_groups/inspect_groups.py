"""Diagnostic only. Never used to regenerate model predictions."""
import csv,numpy as np,sys,json
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from evaluate import TASKS,csvread,read
CLASSES=['Aves','Amphibia','Insecta','Mammalia']
def main():
    rows=csvread(ROOT/'scored.csv')
    sounds={q['path']:q for q in rows}
    data=[]
    for k in ['perch','song']:
        z=np.load(ROOT/(k+'_readout.npz'))
        groups=z['groups']
        byfile={p:j for j,p in enumerate(z['paths'])}
        remain=[r for r in rows if r['shown']=='0']
        oracle=[];typical=[]
        for j in range(27):
            sel=[p for p,g in zip(z['paths'],groups) if g==j and sounds[p]['shown']=='0']
            c=Counter(sounds[p]['bio_class'] for p in sel)
            most=c.most_common(1)[0]
            x=z['grouped'][j];a=z['individual'][j]
            y=z['reps'][j*3:j*3+3]
            ex=[sounds[p]['bio_class'] for p in y]
            q=dict(encoder=k,group=j+1,total=len(sel),modal=most[0],modal_n=most[1],purity=most[1]/len(sel),examples=' '.join(ex),
                astra=CLASSES[x.argmax()],individual=CLASSES[a.argmax()],
                typical_correct=int(CLASSES[x.argmax()]==most[0]),individual_correct=int(CLASSES[a.argmax()]==most[0]),
                representative_modal=sum(u==most[0] for u in ex),
                **{l:c[l] for l in CLASSES},**{l+'_percent':round(x[i]*100) for i,l in enumerate(CLASSES)})
            data.append(q)
            typical.append(q['modal'])
        # Score the best possible constant answers to each task within each group, with hindsight.
        for task in TASKS:
            rr=[r for r in remain if r['task']==task]
            best=sum(r['path'] not in byfile and r['gold']=='0' for r in rr)
            for j in range(27):
                gold=[int(r['gold']) for r in rr if r['path'] in byfile and groups[byfile[r['path']]]==j]
                best+=max(sum(gold),len(gold)-sum(gold))
            oracle.append(best/len(rr))
        print(k,'independent oracle per raw group and task',np.round(100*np.array(oracle),2),round(100*np.mean(oracle),2))
        subset=[x for x in data if x['encoder']==k]
        print('modal class ceiling',round(sum(x['modal_n'] for x in subset)/sum(x['total'] for x in subset)*100,2),'representative agreement',sum(x['representative_modal'] for x in subset),'correct modal classes',sum(x['typical_correct'] for x in subset),sum(x['individual_correct'] for x in subset))
        print('truth modes',Counter(typical),'Astra modes',Counter(x['astra'] for x in subset))
        print('incorrect',[(x['group'],x['modal'],round(x['purity'],2),x['astra'],x['total']) for x in subset if not x['typical_correct']])
        for fn in ['group','single']:
            pr=z[fn].argmax(1)
            cc=Counter(CLASSES[pr[byfile[p]]] for p in byfile if sounds[p]['shown']=='0')
            print(k,fn,'top classes on unshown',dict(cc))
    with (ROOT/'groups.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
if __name__=='__main__':main()
