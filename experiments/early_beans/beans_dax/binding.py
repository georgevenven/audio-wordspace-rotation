"""Exploratory check for the effect of knowing the opening events are complementary."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from common import read,save,check
from evaluate import normalized,boot_matrix,estimate


def role_evidence(codes,case,kind):
    refs=case['refs']
    first,second=case['transcript'][:2]
    evidence=[]
    for q,name in zip(codes[2:4],(first,second)):
        k=refs.index(name)
        evidence.append(normalized(q,codes[k],kind)-normalized(q,codes[1-k],kind))
    return evidence


def sign(x):
    return (1 if x>0 else -1 if x<0 else 0)


def main():
    check('main_results.sha256')
    rows=read('joined.json')
    code=read('codes.json')
    dense=read('continuous.json')
    out={}
    for panel in ['new','replay']:
        cases=[r for r in rows if r['panel']==panel]
        w=boot_matrix(cases)
        table=[]
        for r in cases:
            i=int(r['id'])-1
            c=code[i]['song']
            a=int(r['refs'][1]==r['gold'][0])
            d=dense[i]['song']
            gaps=[d[0][a]-d[0][1-a],d[1][1-a]-d[1][a]]
            bag=role_evidence(c,r,'bag')
            lcs=role_evidence(c,r,'lcs')
            item=dict(id=r['id'],correct=int(2*r['scores']['paired']['first']),
                      first_has_match=bool(set(c[2])&set(c[a])),second_has_match=bool(set(c[3])&set(c[1-a])))
            for kind,e in [('bag',bag),('lcs',lcs),('dense',gaps)]:
                item[kind]=[sign(e[0]),sign(e[1]),sign(sum(e))]
                assert (sign(sum(e))+1)/2==r['scores']['song_'+kind]['first']
            table.append(item)
        out[panel]={'by_scene':table}
        for typ in ['bag','lcs','dense']:
            z=(np.array([q[typ] for q in table])+1)/2
            results={k:estimate(v,w) for k,v in [('first',z[:,0]),('other',z[:,1]),('both',z[:,2]),('both_vs_first',z[:,2]-z[:,0])]}
            out[panel][typ]=results
            print(panel,typ,[round(v['mean']*100,2) for v in results.values()])
        for label,predicate in [
            ('first_no_shared',lambda q:not q['first_has_match']),
            ('first_neutral_second_positive',lambda q:q['bag'][:2]==[0,1]),
            ('first_no_shared_second_positive',lambda q:not q['first_has_match'] and q['bag'][1]==1),
            ('both_positive',lambda q:q['bag'][:2]==[1,1]),
            ('first_positive_second_neutral',lambda q:q['bag'][:2]==[1,0]),
            ('first_bag_positive',lambda q:q['bag'][0]>0),
            ('first_bag_neutral',lambda q:q['bag'][0]==0),
            ('first_bag_negative',lambda q:q['bag'][0]<0),
            ('conflict',lambda q:q['bag'][0]*q['bag'][1]<0)]:
            items=[q for q in table if predicate(q)]
            if not items:continue
            result=dict(n=len(items),picks=sum(t['correct'] for t in items),both=sum(t['correct']==2 for t in items))
            out[panel][label]=result
            print(panel,label,result)
    save('binding.json',out)


if __name__=='__main__':
    main()
