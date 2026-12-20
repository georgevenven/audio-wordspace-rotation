"""Score immutable predictions on all released rows. Independent official metric cross-check."""
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
from hashlib import sha256
import json,csv,re,sys
import pyarrow.parquet as pq
import numpy as np
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent.parent
sys.path.insert(0,str(BASE/'beans_tier4/official'))
from beans_next.metrics import score_sample

TASKS=['bird-presence','amphibian-presence']
METHODS=['rank','bank','top','mass','uniform','astra_knn','clap_knn']
def csvread(p):
    with p.open() as f:return list(csv.DictReader(f))
def stats(r,k):
    pos=[q for q in r if q['gold']==1];neg=[q for q in r if q['gold']==0]
    tp=sum(a[k] for a in pos);tn=sum(1-a[k] for a in neg)
    sen=tp/len(pos) if pos else None
    spe=tn/len(neg) if neg else None
    return dict(hits=tp+tn,accuracy=(tp+tn)/len(r),sensitivity=sen,specificity=spe,
        balanced=(sen+spe)/2 if pos and neg else None,tp=tp,tn=tn)
def results(rows):
    y=np.array([r['gold'] for r in rows])
    a=int(y.sum());b=len(y)-a
    auc=(float(rankdata([r['score'] for r in rows])[y==1].sum())-a*(a+1)/2)/(a*b) if a*b else None
    return dict(n=len(rows),yes=a,no=b,n_unique=len(set(r['path'] for r in rows)),mass_auc=auc,
                scores={k:stats(rows,k) for k in METHODS})
def main():
    for line in (ROOT/'blind.sha256').read_text().splitlines():
        dig,f=line.split('  ',1)
        assert sha256((ROOT/f).read_bytes()).hexdigest()==dig
    meta=BASE/'beans_crow/cache/metadata.parquet'
    assert sha256(meta.read_bytes()).hexdigest()=='1ae8b0a890b71a0dcc8cb4b96806315aeaa50f5a9c04082ecdf21cfc53c1776f'
    keys={r['id']:r for r in pq.read_table(meta,filters=[('task','in',TASKS)]).to_pylist()}
    rows=csvread(ROOT/'blind.csv')
    assert len(rows)==len(keys)==3856 and set(keys)=={x['id'] for x in rows}
    dates={(int(r['observation']),int(r['sound'])):r['verified_creation_date_utc'] for r in csvread(ROOT/'source_dates.csv')}
    for r in rows:
        m=keys[r['id']]
        assert r['path']==m['audio_paths'][0] and r['task']==m['task']
        s=m['source_datasets'][0];d=''
        if s=='inaturalist':
            obs=int(re.fullmatch(r'inat_(\d+).wav',m['source_file_paths'][0])[1])
            sound=int(m['source_audio_ids'][0].split(':')[1])
            d=dates[obs,sound]
        key=m['messages'][1]['content'].strip()
        assert key in ['Yes','No']
        r.update(source=s,observed_upload=d,gold=int(key=='Yes'),score=float(r['score']),taxon=json.loads(m['metadata'])['class'])
        for k in METHODS:
            r[k]=int(r[k])
            ans=['No','Yes'][r[k]]
            off=score_sample(SimpleNamespace(labels=key,metadata={}),post=SimpleNamespace(text=ans),raw_predictions=[ans],task_type='presence_binary')
            assert off['top1_accuracy']==int(ans==key)
    out={}
    for t in TASKS:
        group=[r for r in rows if r['task']==t]
        assert sum(r['gold'] for r in group)*2==sum(r['rank'] for r in group)*2==len(group)
        sets={'all':group,'fresh':[r for r in group if r['panel']=='fresh'],
            'post_snapshot':[r for r in group if r['observed_upload']>='2025-04-01'],
            'post_snapshot_fresh':[r for r in group if r['observed_upload']>='2025-04-01' and r['panel']=='fresh'],
            'inat':[r for r in group if r['source']=='inaturalist'],'xc':[r for r in group if r['source']=='xeno-canto']}
        out[t]={k:results(v) for k,v in sets.items()}
        print(t)
        for k,v in out[t].items():
            print(k,'N',v['n'],'positive',v['yes'],'AUC',round(v['mass_auc'],4),' '.join(m+' '+str(round(x['accuracy']*100,2)) for m,x in v['scores'].items()))
        print('bank',out[t]['all']['scores']['bank'])
    (ROOT/'summary.json').write_text(json.dumps(out,indent=1)+'\n')
    with (ROOT/'scored.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
if __name__=='__main__':main()
