"""Independent paired score check for the single-pass orientation experiment, without model weights."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'proof'))
from portable import LETTERS,read,pair_delta,prepare,verify_files,sha,ROUNDING
import numpy as np

FOLDER=ROOT/'turn'


def pick(obs):
    z=np.array(obs['logits'],float)
    assert np.isfinite(z).all() and z.shape==(4,)
    answer=int(z.argmax())
    assert LETTERS[answer]==obs['top']
    return answer


def load():
    fmt=json.loads((ROOT/'proof/format.json').read_text())
    original={r['item']:r for r in read('outputs.csv') if r['mode']=='span' and r['seed']=='100'}
    data={}
    for r in map(json.loads,(ROOT/'orient/beans.jsonl').open()):
        group,k,setting=r['key']
        assert (k,setting) not in data and r['input_sha']==fmt['prompt_sha']
        assert r['signal_sha']==original[k]['signal_hash']
        assert len(r['slot_sha'])==len(r['vector_sha'])==64
        data[k,setting]=r
    with np.load(ROOT/'induction/codes.npz',allow_pickle=False) as f:
        codes=dict(zip(f['sources'],f['codes'],strict=True))
    output=[]
    fields=sorted({key[1] for key in data})
    assert len(fields)==13 and len(data)==8320
    for q in read('questions.csv'):
        k=q['item']
        inputs=[q[s] for s in 'ABCDQ']
        vectors,nearest,_=prepare(np.stack([codes[f] for f in inputs]))
        prev=original.pop(k)
        h=sha(vectors['span'])
        if h!=prev['signal_hash']:
            assert h==ROUNDING['pairs'][k+'/span/100'][0]
        pred=dict(cosine=nearest,random=int(np.argmax([float(prev[s]) for s in LETTERS])))
        for method in fields:
            r=data.pop((k,method))
            assert r['key'][0]==q['group']
            pred[method]=(pick(r)-int(method.startswith('cycle')))%4
        output.append((q['group'],k,inputs,LETTERS.index(q['truth']),pred))
    assert not data and not original and len(output)==640
    return output


def subset(rows,group):
    files=np.array([r[2] for r in rows])
    y=np.array([r[3] for r in rows])
    predictions={key:np.array([r[4][key] for r in rows]) for key in rows[0][4]}
    with np.load(ROOT/'results/disjoint.npz',allow_pickle=False) as f:
        if group in f:
            mask=f[group]
            np.testing.assert_array_equal(f[group+'_id'],np.array([r[1] for r in rows]))
            assert mask.shape==(1000,len(rows))
            assert all(len(set(files[a].ravel()))==5*int(a.sum()) for a in mask)
        else:mask=None
    out={'n':len(rows),'queries':len(set(files[:,4])),'files':len(set(files.ravel()))}
    for title,target in [('accuracy',y),('agreement',predictions['cosine'])]:
        correct={k:(v==target).astype(int) for k,v in predictions.items()}
        part={'right':{k:int(x.sum()) for k,x in correct.items()}}
        for a,b in [('rigid','random'),('rigid','subspace'),('rigid','cosine'),
                    ('translated','rigid'),('translated','random'),('rigid','broken')]:
            delta=correct[a]-correct[b]
            stats=pair_delta(delta,files)
            if mask is not None:
                gains=(mask*delta).sum(1)/mask.sum(1)
                stats['disjoint_points']=np.quantile(100*gains,[0.,.025,.5,.975,1.]).tolist()
                stats['positive_of_1000']=int((gains>0).sum())
            part[a+'_minus_'+b]=stats
        out[title]=part
    return out


def summarize():
    verify_files()
    observations=load()
    groups={name:[r for r in observations if r[0]==name] for name in ['crow','otter','unseen','zebra']}
    groups['combined']=[r for r in observations if r[0]!='zebra']
    groups['without_repeats']=[r for r in groups['combined'] if len(set(r[2]))==5]
    output={name:subset(rows,name) for name,rows in groups.items()}
    official=json.loads((ROOT/'orient/beans-scores.json').read_text())
    for name,r in output.items():
        if name!='without_repeats':
            for label in ['accuracy','agreement']:
                for method,results in official[name][label].items():
                    key='cosine' if method=='nearest' else method
                    assert r[label]['right'][key]==results['right']
                a=r[label]['rigid_minus_random']
                b=official[name][label]['random']
                assert [a['gained'],a['lost']]==[b['wins'],b['losses']]
                np.testing.assert_allclose(a['query_bootstrap_95_points'],np.array(b['diff_ci95'])*100,atol=1.e-8)
        rr=r['accuracy']['right']
        print(f"{name:<16} n={r['n']:3d}    random {rr['random']:3d}    rigid {rr['rigid']:3d}"
              f"    translated {rr['translated']:3d}    cosine {rr['cosine']:3d}")
    return output


if __name__=='__main__':
    report=summarize()
    target=FOLDER/'paired.json'
    if sys.argv[1:]==['--write-local'] and not target.exists():
        target.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    assert report==json.loads(target.read_text())
    print('Verified all scores. Rigid minus random on the three paper tasks, in percentage points')
    for name in ['accuracy','agreement']:
        print(name,report['combined'][name]['rigid_minus_random'])
