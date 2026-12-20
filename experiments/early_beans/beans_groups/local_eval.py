"""Use exactly the same primary and secondary subsets."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from evaluate import csvread,report,check_hash
def main():
    check_hash('local.sha256')
    rows=csvread(ROOT/'scored.csv')
    extra=csvread(ROOT/'local_blind.csv')
    methods=[k for k in list(extra[0])[1:] if not k.endswith('_score')]
    for r,a in zip(rows,extra,strict=True):
        assert r['id']==a['id']
        r.update(a);r['gold']=int(r['gold'])
    novel={r['species'] for r in rows if int(r['shown'])}
    sets={'unshown':[r for r in rows if r['shown']=='0'],'all':rows,'novel_species':[r for r in rows if r['species'] not in novel]}
    out={k:report(v,methods) for k,v in sets.items()}
    for name,r in out['unshown']['methods'].items():
        print(name,' '.join('%5.2f'%(100*a['accuracy']) for a in r['tasks'].values()),'mean',round(100*r['macro'],2),
              'mammal sensitivity',round(100*r['tasks']['mammal-presence']['sensitivity'],2))
    (ROOT/'local.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':main()
