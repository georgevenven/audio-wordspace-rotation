"""Verify the specialist targets directly against the paper and add both general releases."""
from comparison import *
import re
from collections import defaultdict

BASELINES=['v1.0','v1.1','specialist','strongest']


def cell(value,row,coverage):
    frac=row['tier']!=4 and row['metric'] in ('accuracy','macro_f1','band_iou')
    n=float(Decimal(value)/(100 if frac else 1))
    if row['metric'] in ('accuracy','macro_f1','band_iou'):assert 0<=n<=1.
    return dict(value=n,parsed=coverage)


def paper():
    # Isolate Tables 3–6. Only NatureLM lines are used.
    text=(ROOT/'sources/beans.txt').read_text()
    start=text.index('Table 3. BEANS-Next Tier 1')
    labels=[r for r in TASKS if r['target'] is not None]
    out={t['task']:{} for t in labels}
    for tier in range(1,5):
        subset=[r for r in labels if r['tier']==tier]
        if tier==2:
            assert [x['task'] for x in subset[:4]]==LABELS
            subset=[subset[i] for i in [0,2,1,3]]+subset[4:]
        if tier==4:
            assert [r['task'] for r in subset]==[T4[q] for q in ['gibbon','otter','dcase','crow','unseen']]
        begin=text.index(f'Table {tier+2}. BEANS-Next Tier {tier}',start)
        end=text.index(f'Table {tier+3}. BEANS-Next Tier {tier+1}',begin) if tier<4 else text.index('NatureLM-audio T4 ',begin)
        if tier==4:end=text.index('\n',end)
        lines=text[begin:end].splitlines()
        for name in BASELINES[:3]:
            ident='NatureLM-audio '+(f'T{tier}' if name=='specialist' else name)
            selected=[z.strip()[len(ident):].strip() for z in lines if z.strip().startswith(ident+' ')]
            if tier==4 and name=='v1.0':
                assert not selected
                continue
            assert len(selected)==(2 if tier==3 else 1),(ident,selected)
            terms=' '.join(selected).split()
            for r in subset:
                val=terms.pop(0)
                pct=None
                if r['lower']:
                    token=terms.pop(0)
                    assert token.endswith('%')
                    pct=float(token[:-1])/100.
                o=cell(val,r,pct)
                if name=='specialist':assert r['target']==o['value'],(r,selected)
                out[r['task']][name]=o
            assert terms==[]
    for r in labels:
        refs=out[r['task']]
        best=(min if r['lower'] else max)(x['value'] for x in refs.values())
        tied=[k for k,v in refs.items() if v['value']==best]
        # In case of a printed tie, give the benefit of the higher parse rate.
        ref=max(tied,key=lambda k:refs[k]['parsed'] or 1.)
        refs['strongest']=dict(**refs[ref],source=ref)
    return out


def main(draft):
    verify=paper()
    assert len(verify)==40 and sum('v1.0' in v for v in verify.values())==35
    if not draft:check(R/'comparison.sha256')
    data=jread(ROOT/'cache/comparison-draft.json' if draft else R/'comparison.json')
    rows=[]
    for r in data['rows']:
        if r['task'] not in verify:continue
        for arm in COLUMNS:
            obs=r[arm]
            if not obs:
                assert draft
                continue
            for label,ref in verify[r['task']].items():
                z=relative(obs['value'],dict(r,target=ref['value']))
                if label=='specialist':assert obs['result']==z
                matched=r['n']==r['table_n']
                rate=ref['parsed']
                usable=matched and (rate is None or rate>=.95) and obs['scored']>=.95*r['n']
                rows.append(dict(task=r['task'],name=r['name'],tier=r['tier'],metric=r['metric'],lower=r['lower'],
                      column=arm,method=obs['method'],score=obs['value'],n=r['n'],scored=obs['scored'],
                      comparator=label,target=ref['value'],published_n=r['table_n'],parse_rate=rate,
                      chosen_reference=ref.get('source',label),result=z,same_size=matched,strict=usable))
    report={}
    for name in ['all','same_size','strict','T1','T2','T3','T4']:
        s=[r for r in rows if name=='all' or (name[:1]=='T' and r['tier']==int(name[1:]))
           or (name in ['same_size','strict'] and r[name])]
        report[name]={}
        for c in COLUMNS:
            scores=report[name][c]={}
            for b in BASELINES:
                items=[r for r in s if r['comparator']==b and r['column']==c]
                tallies=Counter(x['result'] for x in items)
                scores[b]=dict(n=len(items),ahead=tallies['ahead'],behind=tallies['behind'],tie=tallies['tie'])
            if name in ('all','strict') or c=='language':
                print(name,c,[str(z['ahead'])+'+'+str(z['tie'])+'/'+str(z['n']) for z in scores.values()])
    if draft:
        save(ROOT/'cache/versions-draft.json',dict(benchmarks=verify,groups=report))
        return
    assert len(rows)==3*(35+40*3)
    csvfile(R/'versions.csv',rows)
    save(R/'versions.json',dict(benchmarks=verify,groups=report))
    freeze(R/'versions.sha256',[R/'versions.csv',R/'versions.json',R/'comparison.sha256',
        ROOT/'sources/beans.txt',ROOT/'docs/versions.md',Path(__file__)])


if __name__=='__main__':main('--draft' in sys.argv)
