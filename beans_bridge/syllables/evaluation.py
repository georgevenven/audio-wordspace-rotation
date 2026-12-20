"""Scoring independent of the decoder. Times are milliseconds, with half-open spans."""
from collections import Counter
from itertools import product
from pathlib import Path
import re
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

from common import ROOT,H,hashfile,jread
from extract import SOURCE,F,COMPLETE


def interpret(text,extended=False):
    """Do not infer times, sort spans or repair overlaps. Keep invalid rows visible."""
    units=[]
    bad=[]
    motif=None
    pattern = r'([0-9]{1,4})\s+([0-9]{1,4})\s+([A-Z]+)' if extended else r'([0-9]{1,4})\s+([0-9]{1,4})\s+([A-Z])'
    for line,raw in enumerate(text.splitlines(),1):
        s=raw.strip()
        if not s:
            continue
        if motif is not None:
            bad.append((line,'after_motif',s))
            continue
        m = re.fullmatch(r'MOTIF\s+([A-Z]+)',s)
        if m:
            motif=m[1]
            continue
        m = re.fullmatch(pattern,s)
        if m is None:
            bad.append((line,'format',s))
            continue
        a,b=5*int(m[1]),5*int(m[2])
        if not 0<=a<b<=5000:
            bad.append((line,'bounds',s))
        elif units and a<units[-1][1]:
            bad.append((line,'overlap',s))
        else:
            units.append((a,b,m[3]))
    if motif is None:
        bad.append((0,'missing_motif',''))
    elif motif!='NONE' and len(motif)<2:
        bad.append((0,'short_motif',motif))
    return units,motif,bad


def retime(units,lag):
    result = []
    for a,b,t in units:
        u = (a-lag)%5000
        v = u+b-a
        result.append((u,min(v,5000),t))
        if v>5000:
            result.append((0,v-5000,t))
    return sorted(result)


def labels(units):
    frame = np.arange(1000)*5+2.5
    y = np.full(len(frame),-1)
    index={}
    for a,b,t in units:
        ids=(frame>=a)&(frame<b)
        assert np.all(y[ids]==-1)
        y[ids]=index.setdefault(t,len(index))
    return y


def f1(n,p,q):
    return 2*n/(p+q) if p+q else 1.


def paired(pred,ref):
    """Compute all boundary hits, then use maximum-weight type matching within the clip."""
    a = np.array([p[:2] for p in pred],float).reshape(-1,2)
    b = np.array([p[:2] for p in ref],float).reshape(-1,2)
    for x in (a,b):
        assert np.all(x[:,1]>x[:,0]) and np.all(x[1:,0]>=x[:-1,1]-1e-6)
        assert np.all((x>=0)&(x<=5000))
    overlap = np.minimum(a[:,None,1],b[:,1])-np.maximum(a[:,None,0],b[:,0])
    extent = np.maximum(a[:,None,1],b[:,1])-np.minimum(a[:,None,0],b[:,0])
    hit = 2*overlap>extent
    assert np.all(hit.sum(1)<=1) and np.all(hit.sum(0)<=1)
    px=list(dict.fromkeys(x[2] for x in pred))
    rx=list(dict.fromkeys(x[2] for x in ref))
    counts=np.zeros((len(px),len(rx)),int)
    indices={int(i):int(j) for i,j in zip(*hit.nonzero(),strict=True)}
    for i,j in indices.items():
        counts[px.index(pred[i][2]),rx.index(ref[j][2])]+=1
    rows,cols=linear_sum_assignment(counts,maximize=True)
    binding={px[i]:rx[j] for i,j in zip(rows,cols,strict=True) if counts[i,j]>0}
    correct={i:j for i,j in indices.items() if binding.get(pred[i][2])==ref[j][2]}
    timing={}
    for delta in (20,50):
        # Earliest finishing compatible reference/estimate. Both lists have increasing endpoints.
        i=j=0
        hits=0
        while i<len(pred) and j<len(ref):
            change=a[i]-b[j]
            if np.all(abs(change)<=delta):
                hits+=1
                i+=1
                j+=1
            elif np.any(change< -delta):
                i+=1
            else:
                j+=1
        timing[delta] = hits
    return indices,correct,timing,binding


def occurrence(starts,span):
    return len(starts)>=2 and max(starts)-min(starts)>=span


def repeated(seq):
    # A pair is recurrent only if there are two disjoint occurrences of that bigram.
    patterns={}
    for i,pair in enumerate(zip(seq,seq[1:])):
        patterns.setdefault(pair,[]).append(i)
    return {i for v in patterns.values() if occurrence(v,2) for i in v}


def motif_checks(pred,ref,correct,motif):
    seq = [x[2] for x in pred]
    truth=[x[2] for x in ref]
    rep,goal = repeated(seq),repeated(truth)
    valid = {i:correct[i] for i in rep if i in correct and correct.get(i+1)==correct[i]+1
             and correct[i] in goal}
    result=dict(repeated_pairs=len(rep),reference_pairs=len(goal),correct_pairs=len(valid),
                repeat_f1=f1(len(valid),len(rep),len(goal)))
    requested = bool(motif and motif!='NONE' and len(motif)>=2)
    found=[]
    matched=[]
    if requested:
        for i in range(len(seq)-len(motif)+1):
            if seq[i:i+len(motif)]!=list(motif):
                continue
            found.append(i)
            if i in correct and all(correct.get(i+t)==correct[i]+t for t in range(len(motif))):
                matched.append(i)
    return {**result,'motif_claimed':requested,'motif_in_reply':requested and occurrence(found,len(motif)),
        'motif_supported':requested and occurrence(matched,len(motif))}


def evaluate(pred,ref,motif=None,legacy=None):
    n,m=len(pred),len(ref)
    temporal,joint,timing,binding=paired(pred,ref)
    x,y=labels(pred),labels(ref)
    both=(x>=0)&(y>=0)
    song=(x>=0)|(y>=0)
    vocal=y>=0
    ari=float(adjusted_rand_score(x[both],y[both])) if np.any(both) else None
    def canonical(u):
        table={}
        return [table.setdefault(t,len(table)) for _,_,t in u]
    row=dict(n_units=n,n_ref=m,n_types=len(binding.keys()|{p[2] for p in pred}),
        ref_types=len({r[2] for r in ref}),joint_hits=len(joint),iou_hits=len(temporal),
        joint_f1=f1(len(joint),n,m),event_f1=f1(len(temporal),n,m),
        hits20=timing[20],hits50=timing[50],f1_20=f1(timing[20],n,m),f1_50=f1(timing[50],n,m),
        voiced_agreement=float(1.-np.mean((x>=0)!=(y>=0))),voiced_iou=float(both.sum()/song.sum()) if song.any() else 1.,
        silent_iou=float((~song).sum()/(~both).sum()) if (~both).any() else 1.,
        shared_frames=int(both.sum()),ari=ari,vocal_ari=float(adjusted_rand_score(x[vocal],y[vocal])),
        exact_sequence=bool(canonical(pred)==canonical(ref)),active_fraction=float(np.mean(x>=0)),
        grid20=float(np.mean([t%100==0 for p in pred for t in p[:2]])) if pred else None,
        **motif_checks(pred,ref,joint,motif))
    if legacy is not None and max(row['n_types'],row['ref_types'])<26:
        effective,_=legacy.score(pred,ref,np.arange(0,5001,5))
        for key in ('joint_f1','event_f1','n_units','iou_hits','joint_hits','f1_20','f1_50','voiced_iou',
                    'shared_frames','ari','exact_sequence'):
            if row[key] is not None:
                assert np.isclose(row[key],effective[key],atol=1.e-9),(key,row[key],effective[key])
    return row,dict(temporal=list(temporal.items()),correct=list(joint.items()))


def sources():
    sys.path.insert(0,str(SOURCE))
    import score as legacy
    assert Path(legacy.__file__).resolve()==SOURCE/'score.py'
    for line in (SOURCE/'results.sha256').read_text().splitlines():
        h,name=line.split(maxsplit=1)
        if name in ('details.json','timing/details.json','neighbors/details.json'):
            assert hashfile(SOURCE/name)==h
    ref=jread(SOURCE/'details.json')
    local=jread(SOURCE/'timing/details.json')
    graph=jread(SOURCE/'neighbors/details.json')
    assert sorted(ref)==sorted(COMPLETE)
    return legacy,ref,local,graph


def earlier(c,ref,local,graph):
    prev=ref[c]['predictions']
    sources={**{'astra_'+a:prev[a] for a in ('codes','full','anchors','shuffle')},
             'energy_astra':graph[c]['neighbors'],'energy_ward':local[c]['ward'],
             'energy_single':graph[c]['single']}
    return sources


def tests():
    p,m,b=interpret('0 10 A\n12 25 B\n24 50 X\n51 55 AB\nMOTIF AB')
    assert len(b)==2 and m=='AB' and p==[(0,50,'A'),(60,125,'B')]
    assert retime(p,20)==[(0,30,'A'),(40,105,'B'),(4980,5000,'A')]
    assert len(interpret('0 10 AA\nMOTIF NONE',True)[0])==1
    ref=[(0,50,2),(60,125,3)]
    assert evaluate(p,ref)[0]['joint_f1']==1
    assert evaluate([(0,25,'A')],ref)[0]['iou_hits']==0
    assert evaluate([(0,26,'A')],ref)[0]['joint_hits']==1
    assert evaluate([(0,50,'A'),(60,125,'A')],ref)[0]['joint_hits']==1
    r=evaluate([],ref)[0]
    assert r['joint_f1']==0 and r['ari'] is None
    p=[(a,a+30,t) for a,t in zip(range(0,240,60),'ABAB')]
    assert evaluate(p,p,'AB')[0]['motif_supported']
    print('Timing cutoff, wrap, color matching, empty, format, motif tests passed.')


if __name__=='__main__':
    tests()
