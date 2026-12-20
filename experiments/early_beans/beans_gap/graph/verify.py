"""Rebuild graph scores using matrix multiplication, check controls and generalization."""
from pathlib import Path
from hashlib import sha256
import csv,json,sys
from collections import Counter
import numpy as np
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parent
FULL=ROOT.parent/'full'
BASE=ROOT.parent.parent
PRES=BASE/'beans_presence'
sys.path.insert(0,str(ROOT.parent))
from compare import TASKS,original
def read(p):return json.loads(p.read_text())
def csvread(p):
    with p.open() as f:return list(csv.DictReader(f))
def auc(v,y):
    p=int(y.sum())
    return float((rankdata(v,axis=0)[y].sum()-p*(p+1)/2)/(p*(len(y)-p)))
def score(r):
    y=np.array([int(x['gold']) for x in r],bool)
    out={}
    for k in ['perch_astra_graph','perch_swapped_graph','perch_pitch_graph','perch_clap_graph','perch_astra_single','neural_astra_single','neural_astra_graph']:
        pred=np.array([int(x[k+'_balanced']) for x in r],bool)
        out[k]=dict(accuracy=float((pred==y).mean()),sensitivity=float(pred[y].mean()),specificity=float(1-pred[~y].mean()),
                     auc=auc([float(x[k]) for x in r],y),hits=int((pred==y).sum()))
    return dict(n=len(r),yes=int(y.sum()),scores=out)
def main():
    paths=read(FULL/'file_scores.json')
    new=np.load(ROOT/'vectors.npz')
    for p,d,s in zip(new['paths'],new['audio_sha256'],new['silent'],strict=True):
        assert d==paths[p]['digest'] and s==paths[p]['silent']
    assert len(set(x['digest'] for x in paths.values()))==3141
    md=pq.read_table(BASE/'beans_crow/cache/metadata.parquet',columns=['id','task','metadata'],filters=[('task','in',TASKS)]).to_pylist()
    species={r['id']:json.loads(r['metadata'])['species'] for r in md}
    meta={r['id']:r for r in csvread(FULL/'scored.csv')}
    q_all=csvread(ROOT/'blind.csv')
    for r in q_all:
        key=meta[r['id']]
        assert key['path']==r['path']
        for k in ('source','gold','observed_upload'):r[k]=key[k]
    refs=read(PRES/'manifest.json')
    excluded={species[r['id']] for r in refs}
    answer=original('m47')
    emb=np.load(FULL/'embeddings.npz')
    z=emb['vectors']
    ix={p:i for i,p in enumerate(emb['paths'])}
    results={}
    for t in TASKS:
        group=[r for r in q_all if r['task']==t]
        samples=[r for r in group if int(r['new'])]
        no_repeat=[r for r in samples if species[r['id']] not in excluded]
        dated=[r for r in samples if r['observed_upload']>='2025-04-01']
        hold=[r for r in read(PRES/'transfer/manifest.json') if r['task']==t]
        holdkeys={h['id'] for h in hold}
        cohort=[r for r in group if r['id'] in holdkeys]
        assert len(cohort)==200 and not any(species[r['id']] in excluded for r in cohort)
        selected=[i for i,r in enumerate(refs) if r['task']==t and not paths[r['path']]['silent']]
        reply=answer[selected]
        source=np.array([refs[i]['source'] for i in selected])
        bank=z[[ix[refs[i]['path']] for i in selected]]
        qpaths=sorted({r['path'] for r in group})
        assert not set(qpaths)&{r['path'] for r in refs if r['task']==t}
        where={p:i for i,p in enumerate(qpaths)}
        queries=z[[ix[p] for p in qpaths]]
        B=queries@bank.T
        silent=np.array([paths[p]['silent'] for p in qpaths])
        Q=queries@queries.T
        np.fill_diagonal(Q,-np.inf)
        Q[:,silent]=-np.inf
        j=np.argsort(-Q,axis=1)[:,:32]
        M=csr_matrix((np.full(len(j)*32,1/32),(np.repeat(np.arange(len(j)),32),j.ravel())),shape=Q.shape)
        A=M@(M@(M@B))
        g=A[:,reply==1].mean(1)-A[:,reply==0].mean(1)
        g[silent]=-2
        assert max(abs(g[where[r['path']]]-float(r['perch_astra_graph'])) for r in group)<1e-10
        ids=[where[r['path']] for r in samples]
        gold=np.array([int(r['gold']) for r in samples],bool)
        observed=((g[ids]>np.median(g))==gold).mean()
        rng=np.random.default_rng(58721)
        acc=[]
        # Permutations preserve every within-source bank vote count.
        for rep in range(50):
            Y=np.tile(reply,(200,1))
            for s in np.unique(source):
                m=source==s
                Y[:,m]=rng.permuted(Y[:,m],axis=1)
            W=Y/np.sum(reply)-(1-Y)/np.sum(1-reply)
            val=A@W.T
            val[silent]=-2
            acc.extend(((val[ids]>np.median(val,axis=0))==gold[:,None]).mean(axis=0))
        null=np.array(acc)
        perm=dict(n=len(acc),mean=float(null.mean()),q95=float(np.percentile(null,95)),
            maximum=float(null.max()),at_least=int((null>=observed).sum()),p_one_sided=float((1+(null>=observed).sum())/(len(null)+1)))
        results[t]={k:score(v) for k,v in [('fresh',samples),('dated_fresh',dated),('new_species_fresh',no_repeat),('original_transfer',cohort)]}
        results[t]['permutation']=perm
        print(t,'real',observed,'permutations',perm)
        for k,v in results[t].items():
            if k!='permutation':print(k,v['n'],v['yes'],round(100*v['scores']['perch_astra_graph']['accuracy'],2))
    (ROOT/'verification.json').write_text(json.dumps(results,indent=1)+'\n')
if __name__=='__main__':main()
