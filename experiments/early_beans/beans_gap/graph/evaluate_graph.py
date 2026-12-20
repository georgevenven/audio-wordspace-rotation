from pathlib import Path
from hashlib import sha256
import csv,json
import numpy as np
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parent
def read(path):
    with path.open() as f:return list(csv.DictReader(f))
def evaluate(sub):
    pos=np.array([r['gold']=='1' for r in sub])
    n=len(sub);p=int(pos.sum())
    scores={}
    for k in sub[0]:
        if not k.endswith(('_single','_graph')):continue
        value=np.array([float(r[k]) for r in sub])
        rank=np.array([r[k+'_balanced']=='1' for r in sub])
        auc=float((rankdata(value)[pos].sum()-p*(p+1)/2)/(p*(n-p)))
        scores[k]=dict(zero=float(((value>0)==pos).mean()),rank=float((rank==pos).mean()),auc=auc)
    return dict(n=n,yes=p,scores=scores)
def main():
    for l in (ROOT/'blind.sha256').read_text().splitlines():
        h,p=l.split('  ',1);assert sha256((ROOT/p).read_bytes()).hexdigest()==h
    keys={r['id']:r for r in read(ROOT.parent/'full/scored.csv')}
    rows=read(ROOT/'blind.csv')
    for r in rows:
        old=keys[r['id']]
        assert old['task']==r['task'] and old['path']==r['path'] and (old['panel']=='fresh')==(r['new']=='1')
        r['gold']=old['gold']
    out={}
    for t in ['bird-presence','amphibian-presence']:
        group=[r for r in rows if r['task']==t]
        extra=[r for r in group if r['new']=='1']
        assert len(extra)==sum(r['task']==t and r['panel']=='fresh' for r in keys.values())
        out[t]=dict(fresh=evaluate(extra),query=evaluate(group))
        print(t,'new files only',len(extra),'zero threshold, upper half, AUROC')
        for k,v in out[t]['fresh']['scores'].items():
            print(k,' '.join(f'{100*x:4.1f}' for x in v.values()))
    (ROOT/'summary.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':main()
