"""Check the archived, saved results without the original environment. Python standard library only."""
import csv,json
from pathlib import Path
from hashlib import sha256
BASE=Path(__file__).resolve().parent
def rows(p):
    with (BASE/p).open() as f:return list(csv.DictReader(f))
def read(p):return json.loads((BASE/p).read_text())
def main():
    for file in ['results.sha256','responses.sha256','blind.sha256','corrections.sha256','local.sha256']:
        for line in (BASE/file).read_text().splitlines():
            digest,p=line.split('  ',1)
            assert sha256((BASE/p).read_bytes()).hexdigest()==digest,p
    r=rows('scored.csv')
    assert len({q['id'] for q in r})==len(r)==4940
    for f in ['extra_blind.csv','local_blind.csv']:
        extra=rows(f)
        assert len(extra)==len(r)
        for x,y in zip(r,extra):
            assert x['id']==y['id']
            x.update(y)
    shown={q['species'] for q in r if q['shown']=='1'}
    sets={'all':r,'unshown':[q for q in r if q['shown']=='0'],'novel_species':[q for q in r if q['species'] not in shown]}
    count=0
    for f in ['summary.json','exploratory.json','local.json']:
        summary=read(f)
        for key,subset in sets.items():
            assert len(subset)==summary[key]['n']
            for method,d in summary[key]['methods'].items():
                acc=[]
                for task,v in d['tasks'].items():
                    if v is None:continue
                    q=[x for x in subset if x['task']==task]
                    ok=sum(x['gold']==x[method] for x in q)
                    assert len(q)==v['n'] and ok==v['hits']
                    assert sum(x['gold']==x[method]=='1' for x in q)==v['tp']
                    assert sum(x['gold']==x[method]=='0' for x in q)==v['tn']
                    acc.append(ok/len(q));count+=1
                assert abs(sum(acc)/len(acc)-d['macro'])<1e-10
                if key=='unshown' and ('group' in method or 'single' in method) and 'raw' not in method:print('%-26s %.2f%%'%(method,100*d['macro']))
    for kind in ['perch','song']:
        g=[v for v in rows('groups.csv') if v['encoder']==kind]
        assert len(g)==27
        for v in g:
            assert v['modal']==max(['Aves','Amphibia','Insecta','Mammalia'],key=lambda a:int(v[a]))
        print(kind,'correct group labels',sum(q['astra']==q['modal'] for q in g),'versus',sum(q['individual']==q['modal'] for q in g))
    print('Verified',count,'task/subset scores,',len(r),'questions.')
if __name__=='__main__':main()
