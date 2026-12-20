"""Recalculate the geometry and score every archived answer without loading a language model."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

# An SVD here has only four rows. Extra BLAS threads make the replay much slower.
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
from scipy.fft import dct
from scipy.special import softmax

FOLDER=Path(__file__).resolve().parent
BASE=FOLDER.parent
MODES=('independent','centered','span','quarter','broken','residual')
LETTERS='ABCD'
ROUNDING=json.loads((FOLDER/'roundoff.json').read_text())
recognized=set()


def read(name):
    with (FOLDER/name).open(newline='') as f:
        return list(csv.DictReader(f))


def sha(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def rotate(x,seed,norm):
    """Recreate a distribution-independent isometry in the Glimmer embedding dimension."""
    rng=np.random.default_rng(8731355+10*seed)
    index=rng.permutation(6656)
    signs=rng.choice(np.array([-1.,1.],'f'),6656)
    y=np.zeros((len(x),6656),'f')
    y[:,index[:x.shape[1]]]=x*signs[:x.shape[1]]
    return dct(y,norm='ortho',axis=1)*norm


def prepare(raw):
    a=raw-raw[:4].mean(0)
    x=a/np.linalg.norm(a,axis=1,keepdims=True)
    r=x[:4].astype(float)
    q=x[4].astype(float)
    _,s,vt=np.linalg.svd(r,full_matrices=False)
    basis=vt[s>s[0]*1e-6]
    assert len(basis)==3
    kept=(q@basis.T)@basis
    noise=q-kept
    # Independent solution in four dual coordinates, matching only the inner products.
    alternative=r.T@np.linalg.pinv(r@r.T,rcond=1.e-12)@(r@q)
    np.testing.assert_allclose(kept,alternative,atol=1.e-7)
    assert np.max(np.abs(r@noise))<2.e-6
    vectors={'independent':raw,'centered':x}
    if np.linalg.norm(noise)<2.e-6:
        null=np.zeros_like(q)
    else:
        null=noise
    maximum=0.
    for key,v in [('span',kept),('quarter',kept+.25*noise),('residual',null)]:
        y=x.copy()
        y[4]=v/max(np.linalg.norm(v),1.e-12)
        vectors[key]=y
        if key=='residual':
            assert np.max(np.abs(r@y[4]))<2.e-6
        else:
            error=np.max(np.abs((r@y[4])*np.linalg.norm(v)-r@q))
            maximum=max(maximum,float(error))
            assert error<2.e-6
            assert np.array_equal(np.argsort(r@q),np.argsort(r@y[4]))
    vectors['broken']=vectors['span']
    assert all(np.array_equal(v[:4],x[:4]) for k,v in vectors.items() if k!='independent')
    return vectors,int(np.argmax(r@q)),maximum


def one(row,bank,readings,norm,strict):
    ids=[row[k] for k in 'ABCDQ']
    vectors,nearest,error=prepare(np.stack([bank[i] for i in ids]))
    guesses={'truth':LETTERS.index(row['truth']),'cosine':nearest}
    for mode in MODES:
        x=vectors[mode]
        logits=[]
        for seed in range(100,103 if mode in MODES[:3] else 101):
            obs=readings.pop((row['item'],mode,seed))
            if strict:
                v=rotate(x,seed,norm)
                if mode=='broken':
                    v[-1]=rotate(x[-1:],seed+5000,norm)[0]
                pair=[sha(x),sha(v)]
                if pair!=[obs['signal_hash'],obs['slot_hash']]:
                    key=f"{row['item']}/{mode}/{seed}"
                    assert pair==ROUNDING['pairs'].get(key),(key,'unrecognized input hash')
                    recognized.add(key)
            logits.append([float(obs[k]) for k in LETTERS])
        assert np.isfinite(logits).all()
        guesses[mode]=int(np.argmax(softmax(logits,axis=1).mean(0)))
        if len(logits)==3:
            guesses[mode+'_first']=int(np.argmax(logits[0]))
    return guesses,error


def pair_delta(delta,files):
    _,groups=np.unique(files[:,4],return_inverse=True)
    counts=np.bincount(groups)
    totals=np.bincount(groups,weights=delta)
    rng=np.random.default_rng(72144)
    samples=[]
    for start in range(0,9999,256):
        ix=rng.integers(len(counts),size=(min(9999-start,256),len(counts)))
        samples.extend(totals[ix].sum(1)/counts[ix].sum(1))
    # Remove every row mentioning one file in any role. This is a sensitivity range, not a CI.
    excluded={}
    for j,episode in enumerate(files):
        for f in set(episode):
            excluded.setdefault(f,[]).append(j)
    deleted=[(delta.sum()-delta[ix].sum())/(len(files)-len(ix)) for ix in excluded.values()]
    return dict(points=float(delta.mean()*100),gained=int((delta>0).sum()),lost=int((delta<0).sum()),
                query_bootstrap_95_points=np.quantile(np.asarray(samples)*100,[.025,.975]).tolist(),
                delete_one_recording_range_points=(np.array([min(deleted),max(deleted)])*100).tolist())


def summarize(obs,files):
    data={k:np.asarray([r[k] for r in obs]) for k in obs[0]}
    out=dict(n=len(obs),queries=len(set(files[:,4])),recordings=len(set(files.ravel())),
             copies=sum(len(set(r))!=5 for r in files))
    for mode,target in [('correct','truth'),('agreement','cosine')]:
        success={k:(x==data[target]).astype(int) for k,x in data.items() if k!='truth'}
        values={k:int(v.sum()) for k,v in success.items()}
        effects={key:pair_delta(success['span']-success[key],files) for key in ('centered','cosine')}
        out[mode]=dict(counts=values,span_minus=effects)
    return out


def verify_files():
    index=BASE/'SHA256SUMS.txt'
    if not index.exists():
        return
    for line in index.read_text().splitlines():
        digest,name=line.split('  ',1)
        assert hashlib.sha256((BASE/name).read_bytes()).hexdigest()==digest,name


def replay(strict=True):
    verify_files()
    fmt=json.loads((FOLDER/'format.json').read_text())
    assert hashlib.sha256(fmt['prompt'].encode()).hexdigest()==fmt['prompt_sha']
    assert fmt['sound_positions']==[181,184,187,190,193]
    rows=read('questions.csv')
    with np.load(BASE/'induction/codes.npz',allow_pickle=False) as f:
        assert f['codes'].shape==(946,5632)
        bank=dict(zip(f['sources'],f['codes'],strict=True))
    outputs=read('outputs.csv')
    table={(r['item'],r['mode'],int(r['seed'])):r for r in outputs}
    assert len(table)==len(outputs)==12*len(rows)==7680
    total=0
    groups={}
    for row in rows:
        item,err=one(row,bank,table,fmt['median_norm']*fmt['gain'],strict)
        total=max(total,err)
        pair=(item,[row[k] for k in 'ABCDQ'])
        groups.setdefault(row['group'],[]).append(pair)
        if row['group']!='zebra':
            groups.setdefault('combined',[]).append(pair)
            if len(set(pair[1]))==5:
                groups.setdefault('no_repeats',[]).append(pair)
    assert not table
    if strict:
        print('Readouts using verified alternate BLAS hashes',len(recognized))
    report={}
    for name,values in groups.items():
        answer,files=zip(*values,strict=True)
        r=summarize(answer,np.array(files))
        report[name]=r
        a=r['correct']['counts']
        print(f"{name:<12} {r['n']:4d} rows. Centered {a['centered']:3d}, projected {a['span']:3d}, cosine {a['cosine']:3d}")
    print('Maximum absolute error after restoring the shared factor',format(total,'.2e'))
    for k in ('correct','agreement'):
        print(k,json.dumps(report['combined'][k],indent=1))
    return dict(max_abs_error=total,results=report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scores-only',action='store_true',help='Skip bitwise comparisons across numerical library versions.')
    args=parser.parse_args()
    result=replay(not args.scores_only)
    expected=FOLDER/'expected.json'
    if expected.exists():
        original=json.loads(expected.read_text())
        assert result['results']==original['results']
        print('All six summaries agree with the saved counts and paired comparisons.')
