"""Build scenes from pinned public call labels. First/second order cannot affect file allocation."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import json
import sys
import pyarrow.parquet as pq

sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import BASE, ROOT, read, save, rank, order, check, answers, TAGS, ARMS

META=BASE/'beans_crow/cache/metadata.parquet'
RELEASE='1ae8b0a890b71a0dcc8cb4b96806315aeaa50f5a9c04082ecdf21cfc53c1776f'
TAXA={'crow':'crow-4way','otter':'giant-otter-4way'}
PANELS=[('crow','new',3),('otter','new',5),('crow','replay',1),('otter','replay',3)]


def files(taxon):
    groups=defaultdict(list)
    seen={}
    rows=pq.read_table(META,filters=[('task','=',TAXA[taxon])]).to_pylist()
    for r in rows:
        m=json.loads(r['metadata'])
        assert m['option_types'][m['correct']]==m['correct_type']
        labels=[m['option_types'][a] for a in 'ABCD']+[m['correct_type']]
        for path,label,name,src in zip(r['audio_paths'],labels,r['source_file_paths'],r['source_audio_ids'],strict=True):
            meta=dict(path=path,label=label,name=name,source_id=src,license=r['license'])
            if path in seen:
                assert seen[path]==meta
            else:
                seen[path]=meta
                groups[label].append(meta)
    assert len(set(r['source_id'] for r in seen.values()))==len(seen)
    return {k:sorted(v,key=lambda r:rank('files',r['path'])) for k,v in groups.items()}


def scene_group(block,taxon,panel):
    tag='group'+str(block)
    ids=[tag+'-'+str(i) for i in range(8)]
    left=set(order('first',ids)[:4])
    names=set(order('display-L',left)[:2]+order('display-R',set(ids)-left)[:2])
    stretches=order(tag+'/warp',range(8))
    schedule=[None,None,0,1,2,3,int(rank('pre',tag)[0],16)%2,2+int(rank('post',tag)[0],16)%2]
    post=['LL','RR','LR','RL','LU' if int(rank('L',tag)[0],16)%2 else 'UL',
           'RU' if int(rank('R',tag)[0],16)%2 else 'UR','UV','UV']
    tasks=order('suffix',ids)
    arm_order=order(tag+'/arms',ARMS)
    rotations=order('rotation',ids)
    for i,key in enumerate(ids):
        refs='DM' if key in names else 'MD'
        first='LR' if key in left else 'RL'
        last=post[tasks.index(key)]
        stretch=schedule[stretches.index(i)]
        rotate=rotations.index(key)%4
        arms={t:arm_order[(n+rotate)%4] for n,t in enumerate(TAGS)}
        events=first+last
        labels=events.translate(str.maketrans('LRUV',refs+'XX'))
        yield dict(key=key,block=block,taxon=taxon,panel=panel,refs=refs,
                   slots=events,stretch=stretch,arms=arms,transcript=labels,gold=answers(labels,stretch))


def demands(r):
    uses=Counter({'L':1,'R':1})
    if r['panel']=='new':
        uses.update('LR'+r['slots'][2:])
    else:
        uses.update(c for c in r['slots'][2:] if c in 'UV')
    return uses


def allocate(pool,records):
    # Assign by the size of each request, breaking ties without using the first-event order.
    todo=sorted(records,key=lambda r:(-max(demands(r).values()),-sum(demands(r).values()),rank('request',r['key'])))
    for r in todo:
        allocated={}
        for role,n in sorted(demands(r).items(),key=lambda t:(-t[1],t[0])):
            choices=[k for k,v in pool.items() if len(v)>=n and k not in allocated.values()]
            assert choices,(r,{a:len(v) for a,v in pool.items()})
            allocated[role]=min(choices,key=lambda k:(-len(pool[k]),rank('type'+r['key']+role,k)))
        bank={letter:[pool[k].pop() for _ in range(demands(r)[letter])] for letter,k in allocated.items()}
        refs=[bank[c][0] for c in 'LR']
        # Within a role the query files have fixed identities regardless of which name comes first.
        taken=Counter(L=1,R=1)
        snd=[]
        for letter in r['slots']:
            if letter in 'LR' and r['panel']=='replay':
                snd.append(bank[letter][0])
            else:
                snd.append(bank[letter][taken[letter]])
                taken[letter]+=1
        r.update(types=allocated,files=refs+snd)
        assert all(taken[k]==v for k,v in demands(r).items())


def backgrounds():
    meta=read('../beans_energy/sources.json')
    groups=read('../beans_energy/panels.json')['groups']
    wave=[f['path'] for g in groups for f in g['files']]
    clips=[dict(path=wave[r['index']],**r) for r in meta if r['seconds']>=2.4]
    return sorted(clips,key=lambda r:rank('background',r['path']))[:96]


def make():
    assert sha256(META.read_bytes()).hexdigest()==RELEASE
    records=[]
    block=0
    for taxon,panel,n in PANELS:
        for _ in range(n):
            records.extend(scene_group(block,taxon,panel))
            block+=1
    for taxon in TAXA:
        allocate(files(taxon),[r for r in records if r['taxon']==taxon])
    records.sort(key=lambda r:rank('screen',r['key']))
    for idx,(r,bg) in enumerate(zip(records,backgrounds(),strict=True)):
        r.update(id=f'{idx+1:02}',bg=bg)
    return records


def main():
    check('design.sha256')
    rows=make()
    assert len(rows)==96 and len({r['bg']['path'] for r in rows})==96
    paths=set()
    for r in rows:
        p={c['path'] for c in r['files']}
        assert paths.isdisjoint(p)
        paths.update(p)
        assert len(p)==sum(demands(r).values())
    print(len(paths),'distinct foreground files plus 96 backgrounds.')
    for taxon,panel,count in PANELS:
        subset=[r for r in rows if r['panel']==panel and r['taxon']==taxon]
        print(taxon,panel,len(subset),'types',len(set(v for r in subset for v in r['types'].values())),
              [dict(Counter(r['gold'][j] for r in subset)) for j in range(4)])
    for tag in TAGS:
        assert Counter(r['arms'][tag] for r in rows)==Counter({a:24 for a in ARMS})
    save('cases.json',rows)


if __name__=='__main__':
    main()
