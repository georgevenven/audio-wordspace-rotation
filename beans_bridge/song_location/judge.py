"""Test attention to the excerpt and the address using complete model answers."""
from collections import Counter,defaultdict
import sys
import numpy as np

from common import ROOT,jread,check,save,freeze
from find import F,PILOT,LETTERS,ARMS,prior,clips,COUNT
from encode import COMPLETE,dataset
from summaries import compare,pair
from metrics import csvout

CHANNELS=('exact','restricted','scan','average')


def metadata():
    old=jread(PILOT/'source.json')['clips']
    pilot={c:dict(bird=old[c]['bird'],dataset={'Z':'zf','B':'bf','C':'canary'}[c[0]]) for c in COMPLETE}
    return {**pilot,**dataset()}


def retrieve(c,design,outputs):
    chosen={}
    rows=[]
    for a in ARMS:
        for i in range(4):
            tag=a+'-'+str(i)
            inp=design[tag]
            report=outputs.pop((c,tag))
            assert report['sha']==inp['sha']
            codes=inp['address']
            origin=(i+int(a=='moved'))%4
            text=report['answer'].strip()
            valid=report['ended'] and len(text)==1 and text in codes
            methods=dict(exact=codes.index(text) if valid else -1,
                         restricted=codes.index(LETTERS[int(np.argmax(report['letters']))]),
                         scan=int(np.argmax(inp['scan'])),average=int(np.argmax(inp['average'])))
            row=dict(clip=c,arm=a,index=i,goal=origin,printed=codes,correct_letter=codes[origin],output=text,
                     valid=int(valid),ended=int(report['ended']))
            for k,j in methods.items():
                if a=='exact':
                    chosen[i,k]=j
                original=chosen[i,k]
                row.update({k+'_choice':j,k:int(j==origin),k+'_position':int(j==(i+2)%4),
                            k+'_same':int(j==original and j>=0),
                            k+'_tracked':int(j==(original+int(a=='moved'))%4 and original>=0)})
            rows.append(row)
    return rows


def summaries(rows,meta):
    by_clip=defaultdict(list)
    for row in rows:
        by_clip[row['clip'],row['arm']].append(row)
    aggregate={}
    data={}
    for a in ARMS:
        sub=[r for r in rows if r['arm']==a]
        aggregate[a]={'n':len(sub),'valid':sum(r['valid'] for r in sub),'ended':sum(r['ended'] for r in sub)}
        for mode in CHANNELS:
            group={}
            for metric in ('','_position','_same','_tracked'):
                field=mode+metric
                values={c:float(np.mean([r[field] for r in v])) for (c,t),v in by_clip.items() if t==a}
                group[metric[1:] or 'accuracy']=float(np.mean(list(values.values())))
                data[a+'/'+field]=values
            group['right']=int(sum(r[mode] for r in sub))
            group['all4']=int(sum(x==1 for x in data[a+'/'+mode].values()))
            group['choices']={str(k):v for k,v in sorted(Counter(r[mode+'_choice'] for r in sub).items())}
            aggregate[a][mode]=group
    tests={}
    for mode in ('exact','restricted'):
        tests[mode]={}
        v=tests[mode]
        for a in ARMS:
            d=data[a+'/'+mode]
            v[a]=compare(d,meta)
            v[a+'_chance']=compare({c:z-.25 for c,z in d.items()},meta)
            if a in ('shifted','shifted_random'):
                v[a+'_position']=compare(pair(d,data[a+'/'+mode+'_position']),meta)
            if a!='exact':
                v['exact_over_'+a]=compare(pair(data['exact/'+mode],d),meta)
        v['shifted_over_random']=compare(pair(data['shifted/'+mode],data['shifted_random/'+mode]),meta)
    return dict(groups=aggregate,effects=tests)


def main():
    check(F/'turns.sha256')
    design=jread(F/'plan.json')['turns']
    outputs=prior()
    meta=metadata()
    table=[]
    for c in clips():
        items=retrieve(c,design[c],outputs)
        table.extend(dict(part='pilot' if c in COMPLETE else 'new',species=meta[c]['dataset'],
                          bird=meta[c]['bird'],**r) for r in items)
    assert not outputs and len(table)==COUNT
    result={}
    for name in ('pilot','new'):
        rows=[r for r in table if r['part']==name]
        result[name]=summaries(rows,meta)
        for k,m in result[name]['groups'].items():
            print(name,k,m['n'],m['valid'],[m[t]['right'] for t in CHANNELS],round(m['exact']['position'],4),
                  round(m['exact']['tracked'],4))
    csvout(F/'graded.csv',table)
    save(F/'scores.json',result)
    freeze(F/'scores.sha256',[F/'turns.sha256',F/'graded.csv',F/'scores.json'])


if __name__=='__main__':
    main()
