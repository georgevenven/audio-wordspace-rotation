"""Freeze every arm before the first call to the extended public scorer."""
from identify import *
import environment
import ocean
import sys

SCOPE=['cbi','esc50','watkins','humbugdb','hiceas','enabirds','rfcx',*SCIENTIFIC]
assert set(SCOPE)==set(SETTINGS)
COLUMNS={'cbi':('open_perch','main'),'esc50':('joint','compiled'),'watkins':('measured','main'),
    'humbugdb':('latent_read','wave_grid_female'),'hiceas':('latent_read','wave_literature'),
    'enabirds':('peak','perch'),'rfcx':('peak','perch')}
COLUMNS.update({k:('open_perch','inventory') for k in SCIENTIFIC})
PAPERS={'cbi':(.778,.808),'esc50':(.820,.360),'watkins':(.788,None),'humbugdb':(.114,.062),
        'hiceas':(.336,None),'enabirds':(.314,None),'rfcx':(.025,None)}
for j,level in enumerate(LEVELS):
    for option,orig in [('cmn',[.181,.116,.035]),('sci',[.238,.041,.035]),('tax',[.343,.148,.308])]:
        PAPERS[f'unseen-{level}-{option}']=(orig[j],None)


def proxy_outputs(level,triplets,raw):
    menu=sci_names(level)
    z=mapping(raw,'proxy-'+level,len(triplets)+1,menu)
    chosen=[menu[v] for v in z.mean(0).argmax(1)]
    return dict(zip(map(tuple,triplets),chosen[:-1],strict=True)),chosen[-1]


def alias_table(level,maps,option):
    names=sci_names(level)
    if option=='tax':
        return lineage(level),lineage(level)
    if option=='sci':
        unchanged={v:v for v in names}
        return unchanged,unchanged
    assert option=='cmn'
    m=maps[level]
    assert names==m['sources']
    choices=m['options']
    lookup=dict(zip(names,[choices[i] for i in m['logits'].mean(0).argmax(1)],strict=True))
    return lookup,jread(A/'aliases.json')[level]['nearest']


def as_names(direct,level,mode,maps,masked,prior):
    table,library=alias_table(level,maps,mode)
    names=sci_names(level)
    prime=sorted(names,key=lambda v:rank('scramble-names',v))
    deranged=dict(zip(prime,prime[1:]+prime[:1],strict=True))
    result={}
    for sound,s in direct.items():
        c=s['closed'];o=s['open']
        assert set(s['proxies']).isdisjoint(blocked(level))
        row={k:registry_name(v,mode) for k,v in o.items()}
        # No per-recording answer is used to create a predicted class name.
        row.update(inventory=table[c['main']],inventory_registry=library[c['main']],
                   inventory_perch=table[c['perch']],inventory_peak=table[c['peak']],
                   inventory_birdnet=table[c['birdnet']],incorrect_binding=table[deranged[c['main']]],
                   masked_hierarchy=library[s['source']],masked_lm=table[masked[tuple(s['proxies'])]],
                   masked_lm_registry=library[masked[tuple(s['proxies'])]],
                   neighbor=registry_name(s['top_neighbor'],mode),masked_prior=table[prior])
        result[sound]=row
    return result


def select(entries,rows):
    return {key:dict(entries[signal_id(r)]) for key,r in rows.items()}


def negative(records,rows,fields):
    # Shift across distinct signal IDs so that exact duplicates are never each other's controls.
    ids=sorted({r['audio'] for r in rows.values()},key=lambda h:rank('name-negative',h))
    assert len(ids)>1
    lookup=dict(zip(ids,ids[1:]+ids[:1],strict=True))
    donor={r['audio']:key for key,r in rows.items()}
    for key,r in rows.items():
        d=donor[lookup[r['audio']]]
        assert rows[d]['audio']!=r['audio']
        for field in fields:
            records[key]['other_'+field]=records[d][field]


def seal():
    inputs=[A/'release.sha256',A/'features.sha256',A/'estimates.sha256',A/'free-estimates.sha256']
    inputs.extend(folder/'answers.sha256' for folder in [BOOK,PROXY,environment.DESC,ocean.O])
    for p in inputs:check(p)
    maps=read_maps()
    translator=answers(PROXY)
    proxy=jread(A/'proxy.json')
    names=jread(A/'named.json')
    choices={k:jread(A/(k+'.json')) for k in SCOPE}
    output={}
    for level in LEVELS:
        masked,prior=proxy_outputs(level,proxy[level],translator)
        for mode in ('sci','cmn','tax'):
            t=f'unseen-{level}-{mode}'
            lookup=as_names(names[level],level,mode,maps,masked,prior)
            output[t]=select(lookup,choices[t])
    for task_name in ['cbi','watkins','enabirds','rfcx']:
        output[task_name]=select(names[task_name],choices[task_name])
    output['esc50']=environment.predict(maps)
    for t,items in ocean.collect_answers().items():
        if t=='watkins':
            assert items.keys()==output[t].keys()
            for k,record in items.items():
                assert record.keys().isdisjoint(output[t][k])
                output[t][k].update(record)
        else:output[t]=items
    assert output.keys()==choices.keys()==COLUMNS.keys()==PAPERS.keys()
    for name in SCOPE:
        rows=choices[name]
        record=output[name]
        assert record.keys()==rows.keys()
        negative(record,rows,[*COLUMNS[name]]+(['masked_lm'] if name in SCIENTIFIC else []))
        methods=next(iter(record.values())).keys()
        assert all(r.keys()==methods and all(isinstance(v,str) and v.strip() for v in r.values())
                   for r in record.values())
        print('frozen',name,len(record),'cases',len(methods),'conditions',flush=True)
    p=A/'locked.json'
    if p.is_file():assert jread(p)==output
    else:save(p,output,True)
    sources=[A/f for f in ('assemble.py','benchmark.py','identify.py','environment.py','ocean.py',
            'interpreter.py','named.json','proxy.json','estimates.json','free-estimates.json')]
    freeze(A/'locked.sha256',[p,*inputs,*sources,ROOT/'docs/survey-scoring.md',ROOT/'docs/survey-options.md',
           ROOT/'field/evaluator.py',ROOT/'field/eval-requirements.txt',ROOT/'survey.sh'])


if __name__=='__main__':seal()
