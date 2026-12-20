"""Credit one-to-one type matches with every missing proposal retained in the denominator."""
import re
import sys

import numpy as np
from sklearn.metrics import adjusted_rand_score
from common import ROOT,H,check,jread,freeze,save
from metrics import csvout
from listen import PILOT,F,COMPLETE,saved,METHODS
from evaluation import evaluate,f1
from report import paired

OLD=('energy_single','energy_ward','energy_astra')
ALL=(*METHODS,'restored',*OLD)


def parse(text,n):
    picked={}
    bad=[]
    for i,line in enumerate(text.splitlines(),1):
        v=line.strip()
        if not v:
            continue
        m=re.fullmatch(r'([0-9]{1,4})\s+([A-Z])',v)
        if m is None:
            bad.append((i,'format',v))
            continue
        j=int(m[1])-1
        if not 0<=j<n:
            bad.append((i,'range',v))
        elif j in picked:
            bad.append((i,'duplicate',v))
        else:
            if picked and j<max(picked):
                bad.append((i,'order',v))
            picked[j]=m[2]
    for j in sorted(set(range(n))-set(picked)):
        bad.append((0,'missing',str(j+1)))
    return picked,bad


def score(picked,times,ref):
    n=len(times)
    pred=[[*times[j],s] for j,s in sorted(picked.items())]
    row,extra=evaluate(pred,ref)
    mat=extra['temporal']
    ari=None
    if len(mat)>1:
        ari=float(adjusted_rand_score([pred[i][2] for i,j in mat],[ref[j][2] for i,j in mat]))
    return dict(assigned=len(pred),proposals=n,n_types=row['n_types'],joint_hits=row['joint_hits'],
                timed=row['iou_hits'],joint_f1=f1(row['joint_hits'],n,len(ref)),
                covered_joint=row['joint_f1'],ari=ari),dict(units=pred,**extra)


def test():
    letters,bad=parse('1 B\n2 BA\n3 C\n2 B\n2 C\n5 D',4)
    assert letters=={0:'B',1:'B',2:'C'} and [b[1] for b in bad]==['format','order','duplicate','range','missing']
    times=[[0,20],[40,60],[70,85]]
    gt=[[*t,l] for t,l in zip(times,[6,6,7])]
    assert score({0:'A',1:'A'},times,gt)[0]['joint_f1']==2/3
    assert score({},times,gt)[0]['joint_f1']==0
    assert score({0:'B',1:'B',2:'A'},times,gt)[0]['joint_f1']==1


def gather():
    check(F/'outputs.sha256')
    check(PILOT/'scores.sha256')
    outputs=saved(F/'outputs.jsonl')
    design=jread(F/'design.json')['clips']
    original=jread(PILOT/'details.json')
    meta=jread(PILOT/'source.json')['clips']
    data=[]
    details={}
    for c in COMPLETE:
        record=original[c]
        ref=record['ref']
        times=design[c]['bounds']
        assert [x[:2] for x in record['methods']['energy_ward']['units']]==times
        details[c]={}
        for a in ALL:
            if a in OLD:
                previous=record['methods'][a]['units']
                assert [u[:2] for u in previous]==times
                picked={i:z[2] for i,z in enumerate(previous)}
                bad=[]
                cut=False
            else:
                r=outputs[c,'swapped' if a=='restored' else a]
                picked,bad=parse(r['answer'],len(times))
                cut=not r['ended']
                if a=='restored':
                    p=design[c]['permutation']
                    picked={p[i]:s for i,s in picked.items()}
            info,raw=score(picked,times,ref)
            strict=not cut and not bad
            data.append(dict(clip=c,bird=meta[c]['bird'],arm=a,**info,strict=strict,
                        strict_joint=info['joint_f1'] if strict else 0.,errors=len(bad),cut=cut))
            details[c][a]=dict(bad=bad,**raw)
    return data,details


def summarize(data):
    all_rows={}
    stats=('joint_f1','strict_joint','ari','n_types','covered_joint')
    for group,prefix in [('all',''),('zebra','Z'),('bengalese','B'),('canary','C')]:
        all_rows[group]={}
        for a in ALL:
            rows=[t for t in data if t['arm']==a and t['clip'].startswith(prefix)]
            total={k:sum(t[k] for t in rows) for k in ('assigned','proposals','joint_hits','timed','strict','cut','errors')}
            mean={}
            for k in stats:
                q=[t[k] for t in rows if t[k] is not None]
                mean[k]=float(np.mean(q)) if q else None
            if group=='all':
                print(a,total['strict'],total['assigned'],{k:round(v,4) if v is not None else v for k,v in mean.items()})
            all_rows[group][a]=dict(n=len(rows),total=total,mean=mean)
    prior=jread(PILOT/'scores.json')['groups']['all']
    for a in OLD:
        assert np.isclose(all_rows['all'][a]['mean']['joint_f1'],prior[a]['mean']['joint_f1'])
    return all_rows


def main():
    test()
    rows,details=gather()
    scores=summarize(rows)
    tests={a:{b:paired(rows,a,b) for b in ALL if b!=a} for a in ('frames','mean','events','neighbors')}
    csvout(F/'paired.csv',rows)
    save(F/'details.json',details,True)
    save(F/'scores.json',dict(groups=scores,pairs=tests))
    freeze(F/'scores.sha256',[F/'outputs.sha256',PILOT/'scores.sha256',F/'details.json',F/'paired.csv',F/'scores.json'])


if __name__=='__main__':
    test() if 'test' in sys.argv else main()
