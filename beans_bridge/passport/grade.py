"""Compare one-step attributes, tested rebinding, and country copying on the same positions."""
from ask import *
from metrics import compare,boot_means,interval
import csv


def summarize(rows):
    correct={q:np.array([r[q]['answer']==r['truth'] for r in rows]) for q in WORDS}
    correct['all']=np.logical_and.reduce(list(correct.values()))
    group=[r['group'] for r in rows]
    table=compare(correct,'country',group)
    for task in WORDS:
        values=[v[task] for v in rows]
        outputs=np.array([r['answer'] for r in values])
        choices=np.array([r['free_answer'] for r in values])
        legal=np.array([r['available'] for r in values])
        data=table[task]
        data['free_legal']=int((choices>=0).sum())
        data['free_accuracy']=float((choices==np.array([r['truth'] for r in rows])).mean())
        data['free_legal_mass_mean']=float(legal.mean())
        data['free_legal_mass_median']=float(np.median(legal))
        data['country_agreement']=float((outputs==np.array([r['country']['answer'] for r in rows])).mean())
        if 'nearest' in rows[0]:
            agree=outputs==np.array([r['nearest'] for r in rows])
            data['matching_cosine']=float(agree.mean())
            data['matching_ci95']=interval(boot_means(agree,group))
    table['all_agree']=float(np.mean([len({v[q]['answer'] for q in WORDS})==1 for v in rows]))
    return table


def change_check(a,b):
    result={}
    for q in WORDS:
        before=np.array([r[q]['answer'] for r in a])
        after=np.array([r[q]['answer'] for r in b])
        y=np.array([r['truth'] for r in a]);z=np.array([r['truth'] for r in b])
        np.testing.assert_array_equal((y+1)%4,z)
        scores=np.column_stack([after==(before+1)%4,before==after,(before==y)&(after==z)])
        boot=boot_means(scores,[v['group'] for v in a])
        result[q]={k:dict(value=float(s.mean()),ci95=interval(boot[:,j])) for j,(k,s) in
            enumerate(zip(('required_change','unchanged','both_correct'),scores.T))}
    return result


def stack(data,g,k,arm,style,group,truth=None,nearest=None):
    r={q:data[g,k,arm,style,q] for q in WORDS}
    one=r['country']
    assert all(v['board']==one['board'] and v['slots']==one['slots'] for v in r.values())
    assert all(np.argmax(v['logits'])==v['answer'] for v in r.values())
    if arm not in ['exact','text']:
        assert truth is not None and nearest is not None
        r['nearest']=one['board'][nearest]
        if arm=='reassigned':
            assert tuple(one['board'])==shifted(assign(k))
        else:
            assert tuple(one['board'])==assign(k)
    else:truth=one['repeat']
    r['truth']=one['board'][truth]
    r['group']=group
    return r


def main():
    for p in [E/'output.sha256',Z/'beans-scores.sha256']:check(p)
    data=stored()
    assert len(data)==N
    with (Z/'beans-scored.csv').open() as f:gold=list(csv.DictReader(f))
    assert len(gold)==640
    report={}
    for style in STYLES:
        text=[stack(data,'text',str(i),'text',style,i//4) for i in range(len(BOARDS)*4)]
        result=dict(text=summarize(text))
        report[style]=result
        all_arms={}
        for arm in CONDITIONS:
            rows=[stack(data,r['domain'],r['id'],arm,style,r['group'],int(r['truth']),int(r['nearest'])) for r in gold]
            for row in rows:
                p=row['country']
                for rule in WORDS:
                    assert p['board']==row[rule]['board']
            all_arms[arm]=rows
            paper=[x for r,x in zip(gold,rows) if r['domain']!='zebra']
            assert len(paper)==600
            result[arm]=dict(main=summarize(paper))
            if arm in ('natural','reassigned'):
                for group in sorted({r['domain'] for r in gold}):
                    result[arm][group]=summarize([s for s,r in zip(rows,gold) if r['domain']==group])
            print(style,arm,{key:round(result[arm]['main'][key]['score'],4) for key in [*WORDS,'all']})
        ordinary=all_arms['natural'];switched=all_arms['reassigned']
        for i,(a,b) in enumerate(zip(ordinary,switched)):
            assert a['country']['slots']==b['country']['slots']
            assert a['country']['slots']!=all_arms['broken'][i]['country']['slots']
        ids=[j for j,r in enumerate(gold) if r['domain']!='zebra']
        result['assignment']=change_check([ordinary[i] for i in ids],[switched[i] for i in ids])
        result['versus_broken']={}
        for q in WORDS:
            values={arm:[rows[i][q]['answer']==rows[i]['truth'] for i in ids]
                  for arm,rows in all_arms.items() if arm in ('natural','broken')}
            result['versus_broken'][q]=compare(values,'natural',[ordinary[i]['group'] for i in ids])['broken']
    for key,value in data.items():
        g,k,c,style,q=key
        assert data[g,k,c,'user',q]['slots']==data[g,k,c,'assistant',q]['slots']
        assert value['sha']==H(prompt(style,q,tuple(value['board']))[0])
    save(E/'scores.json',report)
    freeze(E/'scores.sha256',[E/'output.sha256',Z/'beans-scores.sha256',E/'scores.json',ROOT/'metrics.py',Path(__file__)])


if __name__=='__main__':
    main()
