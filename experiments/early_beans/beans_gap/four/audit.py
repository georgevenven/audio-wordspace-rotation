"""Additional audit. This file only inspects scored results."""
from pathlib import Path
from collections import Counter
import sys,re,json,csv
import numpy as np
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from evaluate_four import T2,report,csvread
def main():
    md=ROOT.parent.parent/'beans_crow/cache/metadata.parquet'
    keys={x['id']:x for x in pq.read_table(md,filters=[('task','in',list(T2))]).to_pylist()}
    rows=csvread(ROOT/'scored.csv')
    dates={(int(r['observation']),int(r['sound'])):r['verified_creation_date_utc'] for r in csvread(ROOT/'source_dates.csv')}
    mapping={'Aves':'bird-presence','Amphibia':'amphibian-presence','Mammalia':'mammal-presence','Insecta':'insect-presence'}
    mismatch=0
    for r in rows:
        m=keys[r['id']]
        d=''
        if r['source']=='inaturalist':
            obs=int(re.fullmatch(r'inat_(\d+).wav',m['source_file_paths'][0])[1])
            sound=int(m['source_audio_ids'][0].split(':')[1])
            d=dates[obs,sound]
        meta=json.loads(m['metadata'])
        r.update(creation=d,species=meta['species'],taxon=meta['class'],score=float(r['score']))
        for k in ['prior','gold','rank','top']:r[k]=int(r[k])
        mismatch+=int((mapping.get(r['taxon'])==r['task'])!=r['gold'])
    print('Gold vs focal taxon mismatches',mismatch)
    species=sorted({r['species'] for r in rows})
    idx={s:i for i,s in enumerate(species)}
    counters=np.zeros((len(species),4,3))
    for r in rows:
        counters[idx[r['species']],list(T2).index(r['task'])]+=[1,r['prior']==r['gold'],r['top']==r['gold']]
    rng=np.random.default_rng(8964)
    draws=[]
    for j in range(100):
        mult=rng.multinomial(len(species),np.full(len(species),1/len(species)),size=100)
        n=(mult@counters.reshape(len(species),-1)).reshape(len(mult),4,3)
        draws.append(n[:,:,1:]/n[:,:,:1])
    boot=np.concatenate(draws)
    def ci(x):return np.quantile(x,[.025,.975]).tolist()
    result=dict(taxa=len(species),questions=len(rows),metadata_mismatch=mismatch,
            date_pairs=len(dates),verified=sum(bool(x) for x in dates.values()),
            recent=sum(x>='2025-04-01' for x in dates.values()),
            macro_interval=ci(boot[:,:,0].mean(1)),macro_gain_over_top=ci((boot[:,:,0]-boot[:,:,1]).mean(1)),tasks={})
    for i,t in enumerate(T2):
        all_t=[r for r in rows if r['task']==t]
        pairs=[r for r in all_t if r['creation']>='2025-04-01']
        full=report(all_t)
        recent=report(pairs)
        assert full==json.loads((ROOT/'summary.json').read_text())[t]['all']
        stats=recent['scores']['prior']
        sp=counters[:,i,0]>0
        equal_species=float(np.mean(counters[sp,i,1]/counters[sp,i,0]))
        result['tasks'][t]=dict(post_snapshot=recent,interval=ci(boot[:,i,0]),
            n_species=int(sp.sum()),equal_species=equal_species,
            recovered=sum(r['prior']==r['gold']!=r['top'] for r in all_t),
            regressed=sum(r['top']==r['gold']!=r['prior'] for r in all_t))
        print(t,'recent',len(pairs),recent['positive'],[(k,round(stats[k]*100,2)) for k in ('accuracy','sensitivity','specificity')],'equal species',round(100*equal_species,1))
    print('cluster bootstrap, macro',result['macro_interval'],'versus top species',result['macro_gain_over_top'])
    (ROOT/'diagnostics.json').write_text(json.dumps(result,indent=1)+'\n')
if __name__=='__main__':main()
