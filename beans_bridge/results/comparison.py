"""Join the frozen procedures to the matching published metric and denominator."""
from common import *
import sys
from functools import lru_cache
from decimal import Decimal, ROUND_HALF_UP
import csv

R=ROOT/'results'
COLUMNS=['initial','language','control']
CHECKS=['protocol','input_audit']
for item in CHECKS:check(R/(item+'.sha256'))
TASKS=jread(R/'protocol.json')
SPLIT={'t1-description-mcq':'description','zebra-description':'zebra','t2-behavior':'behavior'}
EPISODES={t:k for k,t in {**T4,'zebra':'zebra-4way'}.items()}
@lru_cache(maxsize=180)
def source(filename):
    return jread(ROOT/filename)
def where(task,kind):
    if kind=='transfer':return 'transfer/'+SPLIT[task]+'/scores.json',['scores']
    if kind=='meaning':return 'meaning/reports/'+task+'.json',['scores']
    if kind=='crow':return 'crow/scores.json',[]
    if kind=='snr':return 'instruments/snr_scores.json',[task]
    if kind=='pitch':return 'pitch/scores.json',[task]
    if kind=='presence':return 'presence/scores.json',['tasks',task,'methods']
    if kind=='catalog':return 'catalog/taxonomy-scores.json',['tasks',task,'scores']
    if kind in ['sequence','tier4']:return kind+'/scores.json',[EPISODES[task],'scores']
    if kind=='scenes':return 'scenes/scores.json',[task,'scores']
    raise KeyError(kind)
def fetch(row,arm):
    task=row['task'];kind,method=row[arm].split('.')
    filename,path=where(task,kind)
    v=source(filename)
    for k in path:v=v[k]
    x=v[method]
    n=row['n']
    if 'n' in x:assert n==x['n'],(task,x['n'],n)
    scored=x.get('scored',n)
    metric=row['metric']
    if kind in ('scenes','meaning','sequence','tier4'):
        actual=source(filename)
        if kind=='scenes':actual=actual[task]
        if kind in ('sequence','tier4'):actual=actual[EPISODES[task]]
        assert metric==actual['metric'],(task,metric,actual['metric'])
        assert actual['n']==n
    value=x['score']
    if metric in ('accuracy','macro_f1','band_iou','f1'):assert 0<=value<=1
    if metric=='accuracy':assert abs(round(value*n)-value*n)<1.e-6,(task,method,n,value)
    return dict(method=row[arm],value=value,ci95=x.get('ci95'),scored=scored,
                coverage=x.get('coverage'),file=filename,result=relative(value,row))
def rounded(x,places):
    return Decimal(str(x)).quantize(Decimal(1).scaleb(-places),rounding=ROUND_HALF_UP)
def relative(value,row):
    target=row['target']
    if target is None:return 'unpublished'
    p=row['decimals']
    diff=rounded(value,p)-rounded(target,p)
    if row['lower']:diff=-diff
    return 'ahead' if diff>0 else ('behind' if diff<0 else 'tie')
def csvfile(path,data):
    with open(path,'w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(data[0]));out.writeheader();out.writerows(data)
def collect(draft=False):
    inputs={R/'protocol.sha256'};rows=[];flat=[]
    for protocol in TASKS:
        item=dict(protocol)
        for arm in COLUMNS:
            try:
                score=fetch(protocol,arm)
                inputs.add(ROOT/score['file'])
            except FileNotFoundError:
                if not draft:raise
                score=None
            item[arm]=score
        rows.append(item)
        export=dict(protocol)
        for arm in COLUMNS:
            score=item[arm]
            for k in ('value','result','scored','coverage','file'):export[arm+'_'+k]=score[k] if score else ''
            ci=score and score['ci95']
            for j,side in enumerate(['lo','hi']):export[arm+'_'+side]=ci[j] if ci else ''
        flat.append(export)
    tallies={}
    for arm in COLUMNS:
        counts={}
        for tier in [1,2,3,4,'total']:
            q=[r for r in rows if r['target'] is not None and (r['tier']==tier or tier=='total')]
            counts[str(tier)]=dict(Counter((r[arm]['result'] if r[arm] else 'pending') for r in q))
        tallies[arm]=counts
        print(arm,counts['total'],flush=True)
    for row in rows:
        assert row['n']==len(jread(D/(row['task']+'.json')))
    bundle=dict(tallies=tallies,rows=rows)
    if not draft:
        assert len(rows)==45 and sum(r['n'] for r in rows)==37718
        assert all(r[c] for r in rows for c in COLUMNS)
        save(R/'comparison.json',bundle)
        csvfile(R/'comparison.csv',flat)
        freeze(R/'comparison.sha256',[*inputs,Path(__file__),R/'comparison.json',R/'comparison.csv'])
    else:
        save(ROOT/'cache/comparison-draft.json',bundle)
    return bundle
if __name__=='__main__':collect('--draft' in sys.argv)

