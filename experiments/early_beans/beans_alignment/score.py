"""Rescore frozen responses; exchange-pair bootstrap keeps correlated donors together."""
import csv
import json
import re
from hashlib import sha256
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parent
META=ROOT.parent/'beans_crow/cache/metadata.parquet'
FILES={'text':'b37','neural':'d24','wrong':'a61','mel':'f59'}

def verify(folder,what):
    for row in (folder/what).read_text().splitlines():
        check,rel=row.split('  ',1)
        assert sha256((folder/rel).read_bytes()).hexdigest()==check,rel

def read_predictions(folder,code,n=144):
    lines=(folder/'responses'/f'{code}.txt').read_text().splitlines()
    assert len(lines)==n//12
    pred=[]
    for i,line in enumerate(lines):
        label,rest=line.split(None,1)
        assert label==f'{i+1:02d}'
        value=''.join(rest.split())
        assert len(value)==12 and set(value)<=set('ABCD' if i<8 else 'ABC'),(i,value)
        pred.extend(value)
    return pred

def parse_options(text):
    return [v.strip().rstrip(',').strip() for v in re.split(r'\b[a-d]\)\s*',text)[1:]]

def detail(rows):
    # Sample pairs within source, and use the same draws for all comparisons.
    rng=np.random.default_rng(492008)
    lookup={r['id']:i for i,r in enumerate(rows)}
    pairs=[(i,lookup[r['donor']]) for i,r in enumerate(rows) if i<lookup[r['donor']]]
    assert sorted(x for pair in pairs for x in pair)==list(range(len(rows)))
    idx=[]
    for src in sorted(set(r['source'] for r in rows)):
        group=np.array([p for p in pairs if rows[p[0]]['source']==src])
        idx.append(group[rng.integers(len(group),size=(20000,len(group)))].reshape(20000,-1))
    idx=np.hstack(idx)
    correct={k:np.array([int(r[k]==r['gold']) for r in rows]) for k in [*FILES,'longest']}
    report={'n':len(rows),'hits':{k:int(v.sum()) for k,v in correct.items()},'vs':{}}
    for k in ['wrong','text','mel','longest']:
        delta=correct['neural']-correct[k]
        lo,hi=np.quantile(delta[idx].mean(1),[.025,.975])
        report['vs'][k]=dict(gained=int((delta>0).sum()),lost=int((delta<0).sum()),
            changed=sum(r[k]!=r['neural'] for r in rows),difference=float(delta.mean()),ci95=[float(lo),float(hi)])
    return report

def main():
    verify(ROOT,'inputs.sha256')
    verify(ROOT,'responses.sha256')
    assert sha256(META.read_bytes()).hexdigest()=='1ae8b0a890b71a0dcc8cb4b96806315aeaa50f5a9c04082ecdf21cfc53c1776f'
    rows=sum((json.loads((ROOT/f).read_text()) for f in ('manifest.json','behavior.json')),[])
    cards=json.loads((ROOT/'profiles.json').read_text())
    tasks=['t1-description-mcq','t2-behavior']
    release={r['id']:r for r in pq.read_table(META,filters=[('task','in',tasks)]).to_pylist()}
    pred={arm:read_predictions(ROOT,key) for arm,key in FILES.items()}
    out=[]
    for i,(r,c) in enumerate(zip(rows,cards,strict=True)):
        orig=release[r['id']]
        assert r['id']==c['id'] and orig['audio_paths']==[r['path']] and orig['source_datasets']==[r['source']]
        assert orig['task']==tasks[i>=96]
        gold=orig['messages'][1]['content'].strip().upper()
        choices=parse_options(r['options'])
        assert len(choices)==(4 if i<96 else 3) and gold in list('ABCD')[:len(choices)]
        assert choices==parse_options(orig['messages'][0]['content'])
        longest='ABCD'[max(range(len(choices)),key=lambda j:len(choices[j]))]
        out.append(dict(task=orig['task'],id=r['id'],source=r['source'],group=i//12+1,row=i%12+1,
            gold=gold,**{k:v[i] for k,v in pred.items()},longest=longest,donor=c['donor'],
            profile=c['neural'],swap=c['wrong'],logmel=c['mel'],correct_option=choices[ord(gold)-65],options=r['options']))
    with (ROOT/'predictions.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    summary={}
    for task in tasks:
        rows=[r for r in out if r['task']==task]
        rep=detail(rows)
        rep['by_source']={s:detail([r for r in rows if r['source']==s]) for s in ('inaturalist','xeno-canto')}
        summary[task]=rep
        print(task,rep['n'],rep['hits'])
        for k,v in rep['vs'].items():
            print(k,'gains',v['gained'],'losses',v['lost'],'changed',v['changed'],
                'delta and CI in points',np.round(100*np.array([v['difference'],*v['ci95']]),1))
        for k,v in rep['by_source'].items():print(k,v['hits'])
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':main()
