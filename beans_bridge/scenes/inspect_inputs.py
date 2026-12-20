from common import *
import re,csv,numpy as np
from itertools import chain
from collections import defaultdict
bn=[s.split('_')[0] for s in (ROOT/'sources/bn_labels.txt').read_text().splitlines()]
p=[r['name'] for r in csv.DictReader((BASE/'beans_gap/perch/groups.csv').open())]
print('known Perch and BN species',len(p),len(bn))
targs=['t3-vocalization-referring-mcq','t3-vocalization-cooccurrence-binary']+T3[::2]
for task in targs:
    rows=jread(D/(task+'.json'))
    names=Counter()
    vals=defaultdict(list)
    for r in rows:
        q=r['question'].replace('<Audio><AudioHere></Audio>','').strip()
        if task in T3:tags=re.findall(r'\w\) ([^\n]+)',q)
        else:tags=re.findall(r'(?<=[ ])([A-Z][a-z]+ [a-z-]+)',q)
        names.update(tags)
        if not tags:continue
        fname=Path(r['paths'][0]).stem+'.npz'
        for model,labels in [('bn_main',bn),('bn_local',bn),('t3',p)]:
            with np.load(ROOT/'cache'/model/fname) as f:
                m=f['l'].astype('f').max(0)
            s=[m[labels.index(n)] for n in tags if n in labels]
            if not s:continue
            vals[model].append((max(s),min(s),np.median(m),m.max(),np.sum(m>0),np.sum(m>-2),np.sum(m>2)))
    print(task,len(rows),'distinct',len(names),names.most_common(3),'unmapped',sum(names[n] for n in names if n not in p),sum(names[n] for n in names if n not in bn),[(n,c) for n,c in names.items() if n not in p and n not in bn][:8],flush=True)
    if task==T3[0] or 'refer' in task:
        for model,v in vals.items():
            print(model,'high.low.med.global.n>0.n>-2.n>2',np.round(np.quantile(v,[.1,.5,.9],axis=0),2).tolist())
