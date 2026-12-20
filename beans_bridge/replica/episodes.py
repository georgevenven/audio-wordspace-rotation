"""Construct a new, fold-disjoint ESC-50 matching test without access to any previous decisions."""
from common import *
from collections import defaultdict
import csv,sys
import numpy as np
sys.path.insert(0,str(ROOT/'lexicon'))
from generate import M,FEATURES,EXP,ESC

R=ROOT/'replica'


def arrange(rows):
    rng=np.random.default_rng(7812439)
    buckets=defaultdict(list)
    for i,a in enumerate(rows):
        buckets[int(a['fold']),int(a['target'])].append(i)
    assert len(buckets)==250 and {len(x) for x in buckets.values()}=={8}
    bank={r['src_file'] for r in rows if r['fold']=='1'}
    queries={r['src_file'] for r in rows if r['fold']!='1'}
    assert not (bank&queries)
    trials={};key={};chosen=[]
    for fold in range(2,6):
        for category in range(50):
            plan=[(target,stratum) for stratum in ['family','random'] for target in range(4)]
            rng.shuffle(plan)
            for sample,(target,stratum) in zip(buckets[fold,category],plan,strict=True):
                other=[i for i in range(50) if i!=category and (stratum!='family' or i//10==category//10)]
                classes=rng.choice(other,3,replace=False).tolist()
                classes.insert(target,category)
                taken={rows[sample]['src_file']}
                refs=[]
                for label in classes:
                    candidates=[i for i in buckets[1,label] if rows[i]['src_file'] not in taken]
                    i=int(rng.choice(candidates));refs.append(i)
                    taken.add(rows[i]['src_file'])
                assert len(taken)==5
                index=rank('standalone-esc',sample)[:24]
                trials[index]=refs+[sample]
                chosen.extend(refs)
                key[index]=dict(answer=target,group=rank('source-esc',rows[sample]['src_file'])[:20],
                    fold=fold,distractors=stratum,family=category//10)
    assert len(trials)==1600 and Counter(k['answer'] for k in key.values())==Counter({i:400 for i in range(4)})
    assert len({v[-1] for v in trials.values()})==len(trials)
    assert not (set(chosen)&set(v[-1] for v in trials.values()))
    facts=dict(query_sources=len(queries),bank_sources=len(bank),support_set_used=len(set(chosen)),max_reuse=max(Counter(chosen).values()))
    return {k:trials[k] for k in sorted(trials)},key,facts


def immutable(dest,record):
    if dest.exists():assert jread(dest)==record
    else:save(dest,record,True)


def main():
    check(EXP/'design.sha256')
    provenance=jread(EXP/'origin.json')
    assert hashfile(M)==provenance['csv_sha']
    assert hashfile(FEATURES)==provenance['archive_sha']
    rows=list(csv.DictReader(M.open()))
    trials,key,facts=arrange(rows)
    evidence={}
    with np.load(FEATURES,allow_pickle=False) as source:
        assert source['files'].tolist()==[r['filename'] for r in rows]
        for m in ['songmae','dasheng']:
            x=source[m].astype('f')
            assert x.shape[:2]==(2000,50) and np.isfinite(x).all()
            p=x.mean(1)
            evidence[m]=p/np.linalg.norm(p,axis=1,keepdims=True)
            assert np.isfinite(evidence[m]).all()
    # Keep hashes with the construction archive. They never enter the prompt or the embedding calculation.
    ids=[hashfile(ESC/'audio'/r['filename']) for r in rows]
    assert len(set(ids))==len(rows)
    immutable(R/'trials.json',trials)
    immutable(R/'truth.json',key)
    immutable(R/'origin.json',dict(**facts,audio=ids,metadata=hashfile(M),archive=hashfile(FEATURES)))
    dest=R/'vectors.npz'
    if dest.exists():
        with np.load(dest) as p:
            for k,value in evidence.items():np.testing.assert_array_equal(p[k],value)
    else:np.savez(dest,**evidence)
    freeze(R/'trials.sha256',[Path(__file__),R/'trials.json',R/'truth.json',R/'origin.json',dest,
          ROOT/'docs/replication.md',EXP/'origin.json',EXP/'bank_check.json',EXP/'verify_bank.py',EXP/'generate.py'])
    print(len(rows),'unique audio files',len(trials),'episodes',facts)


if __name__=='__main__':main()

