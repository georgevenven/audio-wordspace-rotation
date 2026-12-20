"""Only the scoring stage joins new predictions to BEANS targets."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import sys,json,csv
import numpy as np
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT.parent)]
from score import score_binary,ci,release,TASKS
from prepare_holdout import heldout
MODES=['neural','swapped','mel','hz_rule','knn','direct_labels','combined_labels']

def randomization(sim,y,source,gold,silent):
    # Reallocate binary pseudo-labels within bank source, recomputing both means.
    rng=np.random.default_rng(43031)
    draws=[]
    N=20000
    for _ in range(N//500):
        labels=np.tile(y,(500,1))
        for src in np.unique(source):
            m=source==src
            labels[:,m]=rng.permuted(labels[:,m],axis=1)
        p=sim@labels.T
        pred=(p/y.sum())>((sim.sum(1)[:,None]-p)/(len(y)-y.sum()))
        pred[silent]=False
        draws.extend((pred==gold[:,None]).sum(axis=0).tolist())
    return np.array(draws)

def score(task,meta):
    scores=np.load(ROOT/f'{task}.npz')
    train_meta=[meta[k] for k in scores['ref_ids']]
    query=[meta[k] for k in scores['ids']]
    assert all(r['source_datasets']==['inaturalist'] and r['task']==task for r in query)
    assert len(query)==200
    y=np.array([int(r['messages'][1]['content']=='Yes') for r in query])
    assert y.sum()==100
    source=np.array([r['source_datasets'][0] for r in train_meta])
    raw=np.load(ROOT/'vectors.npz')
    silent=np.array([dict(zip(raw['ids'],raw['silent']))[k] for k in scores['ids']])
    short=np.array(['390dd070c9b6389ff98a21de0769850cf9fb1d890369588b506eede3b08bc872' in r['audio_paths'][0] for r in query])
    taxa=np.array([json.loads(r['metadata'])['class'] for r in query])
    species=[json.loads(r['metadata'])['species'] for r in query]
    assert len(set(species))==200
    rng=np.random.default_rng(23456)
    picks=np.hstack([rng.choice(np.where(y==c)[0],size=(20000,100)) for c in (0,1)])
    stats={}
    hit={}
    for name in MODES:
        pred=(scores[name]>0).astype(int)
        hit[name]=(pred==y).astype(int)
        byclass={str(c):score_binary(y[taxa==c],pred[taxa==c]) for c in sorted(set(taxa))}
        auc=float((rankdata(scores[name])[y==1].sum()-5050)/10000)
        stats[name]=dict(**score_binary(y,pred),by_taxon=byclass,auc=auc,ci95=ci(hit[name][picks].mean(1)),
                   excluding_short=score_binary(y[~short],pred[~short]))
    diffs={}
    for name in ['swapped','mel','hz_rule','knn','direct_labels','combined_labels']:
        d=hit['neural']-hit[name]
        diffs['neural-'+name]=dict(delta=float(d.mean()),ci95=ci(d[picks].mean(1)),
                                  gains=int((d>0).sum()),losses=int((d<0).sum()))
    null=randomization(scores['similarity'],scores['votes'],source,y,silent)
    rand=dict(n=len(null),mean=float(null.mean()/200),ci95=ci(null/200),
              p_ge_observed=float((1+(null>=stats['neural']['hits']).sum())/(len(null)+1)))
    rows=[dict(task=task,id=r['id'],species=species[i],taxon=taxa[i],gold=int(y[i]),short=bool(short[i]),
               **{k:int(scores[k][i]>0) for k in MODES},margin=float(scores['neural'][i])) for i,r in enumerate(query)]
    return dict(n_ref=len(train_meta),n_species=len(set(species)),scores=stats,contrasts=diffs,permutation=rand),rows

def main():
    for fname in ['protocol.sha256','amended.sha256','blind.sha256']:
        for line in (ROOT/fname).read_text().splitlines():
            digest,path=line.split('  ',1)
            assert sha256((ROOT/path).read_bytes()).hexdigest()==digest
    meta={r['id']:r for r in release()}
    docs=[json.loads((d/'manifest.json').read_text()) for d in (ROOT.parent,ROOT)]
    groups=[set(json.loads(meta[r['id']]['metadata'])['species'] for r in doc) for doc in docs]
    assert not groups[0]&groups[1] and docs[1]==heldout()
    summary={};output=[]
    print('distinct species in Astra bank and transfer set',len(groups[0]),len(groups[1]),'overlap',len(groups[0]&groups[1]))
    for t in TASKS:
        result,rows=score(t,meta)
        output+=rows
        summary[t]=result
        print(t,result['n_ref'],result['permutation'])
        for name,s in result['scores'].items():
            print(name,s['hits'],'TP TN',s['TP'],s['TN'],'CI',np.round(np.array(s['ci95'])*100,1),'AUC',round(s['auc'],3))
        print('primary vs swapped',result['contrasts']['neural-swapped'])
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (ROOT/'predictions.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(output[0]));writer.writeheader();writer.writerows(output)

if __name__=='__main__':main()
