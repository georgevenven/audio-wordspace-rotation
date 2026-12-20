"""Scoring entry points. Kept separate from prompt and signal generation."""
from common import *
import sys,csv
import numpy as np
from scipy.stats import binomtest
import pyarrow.parquet as pq
sys.path.insert(0,str(OFFICIAL))
from beans_next.metrics.classification import top1_accuracy,accuracy
from beans_next.post_process.answers import question_options,parse_choice_set,normalize_task_answer
from beans_next.runner._utils import compute_dataset_level_metrics
def reference(rows):
    """Join only exact task, ID, original options and recording tuples."""
    assert hashfile(META)==MDIG
    tasks=sorted({r['task'] for r in rows})
    t=pq.read_table(META,columns=['id','messages','audio_paths','task'],filters=[('task','in',tasks)]).to_pylist()
    records={(x['task'],x['id']):x for x in t}
    assert len(t)==len(records)==len(rows)
    values=[]
    for row in rows:
        r=records[row['task'],row['id']]
        m=r['messages']
        assert len(m)==2 and m[0]['content']==row['question'] and m[1]['role']=='assistant'
        assert r['audio_paths']==row['paths']
        values.append(m[1]['content'])
    return values
def letters(rows,raw,multiple=False):
    out=[]
    for r,v in zip(rows,raw,strict=True):
        options=question_options(r)
        s=parse_choice_set(v,options,multiple=multiple)
        assert s is not None,(r['id'],v)
        if options:assert s<=set(options),(v,s,options)
        if not multiple:assert len(s)==1
        out.append(''.join(sorted(s)).upper() or '-')
    return out
def accuracy_official(rows,pred,gold):
    # For MCQ options use the official answer normalizer and independently check exact letters.
    def normalize(r,v):return normalize_task_answer(v,'classification',r).lower()
    a=[normalize(r,v) for r,v in zip(rows,pred,strict=True)]
    b=[normalize(r,v) for r,v in zip(rows,gold,strict=True)]
    assert all(len(x)==1 and x in 'abcdefgh' for x in a+b)
    m=top1_accuracy(a,b)
    assert abs(m-np.mean(np.array(pred)==np.array(gold)))<1e-10
    return m
def csvout(path,rows):
    with Path(path).open('w',newline='') as f:
        dw=csv.DictWriter(f,fieldnames=list(rows[0]))
        dw.writeheader();dw.writerows(rows)
def interval(x):
    return np.quantile(np.asarray(x,dtype=float),[.025,.975]).tolist()
def boot_means(values,groups=None,n=9999,seed=72144):
    v=np.asarray(values,float)
    if v.ndim==1:v=v[:,None]
    if groups is None:groups=np.arange(len(v))
    u,ix=np.unique(groups,return_inverse=True);ng=len(u)
    d=np.bincount(ix);aver=np.zeros((ng,v.shape[1]))
    np.add.at(aver,ix,v)
    rng=np.random.default_rng(seed)
    block=[]
    for j in range(0,n,256):
        draw=rng.integers(ng,size=(min(256,n-j),ng))
        block.append(aver[draw].sum(1)/d[draw].sum(1)[:,None])
    return np.concatenate(block)
def compare(correct,pivot,groups=None):
    names=list(correct);out={}
    v=np.column_stack([correct[k] for k in names]).astype(int)
    b=boot_means(v,groups)
    ix=names.index(pivot)
    for j,k in enumerate(names):
        plus=int(np.sum(v[:,ix]>v[:,j]));minus=int(np.sum(v[:,ix]<v[:,j]))
        out[k]=dict(n=len(v),right=int(v[:,j].sum()),score=float(v[:,j].mean()),ci95=interval(b[:,j]),
            diff=float((v[:,ix]-v[:,j]).mean()),diff_ci95=interval(b[:,ix]-b[:,j]),wins=plus,losses=minus)
        if plus+minus and (groups is None or len(set(groups))==len(groups)):
            out[k]['paired_exact_two_sided']=float(binomtest(plus,plus+minus,.5).pvalue)
    return out
