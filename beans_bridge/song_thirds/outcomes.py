"""Report every arm. Separate prototype development clips and prospective validation."""
from collections import defaultdict
import sys
import numpy as np

from common import ROOT,check,freeze,jread,save
from metrics import csvout
from ask import F,NEW,PILOT,GROUP,COMPLETE,ARMS,group_decision
from scores import judge
from decisions import dataset
from summaries import compare,pair,aggregate

TESTS=[('ordered',v) for v in ('constant','reverse','mixed','printed','random','limited',
                               'single','ward','ward_three')]+[
            ('random','random_constant'),('limited','limited_constant'),('limited','ward_three')]


def scores(keys,data,reference,metadata,peers):
    table=[]
    columns=defaultdict(list)
    for c in keys:
        for label,calls in {**data[c],**peers[c]}.items():
            r=judge(label,calls,reference[c])
            outside=sum(v[2]>'L' for v in calls['units']) if label.startswith('limited') else 0
            row=dict(clip=c,method=label,bird=metadata[c]['bird'],species=metadata[c]['dataset'],
                     beyond=outside,**r)
            table.append(row)
            columns[label].append(row)
    summary={}
    for group in ['all','zf','bf','canary']:
        summary[group]={}
        for name,rows in columns.items():
            entries=[r for r in rows if group=='all' or r['species']==group]
            item=aggregate(entries)
            item['totals']['beyond']=sum(r['beyond'] for r in entries)
            item['totals']['affected']=sum(r['beyond']>0 for r in entries)
            summary[group][name]=item
    contrasts={}
    for key in ['joint_f1','ari','strict_joint']:
        by_arm={m:{a['clip']:a[key] for a in v} for m,v in columns.items()}
        contrasts[key]={a+'-'+b:compare(pair(by_arm[a],by_arm[b]),metadata) for a,b in TESTS}
    return table,dict(groups=summary,contrasts=contrasts)


def pilot_rows():
    raw=jread(PILOT/'details.json')
    d=jread(PILOT/'source.json')['clips']
    source=jread(GROUP/'details.json')
    trial=jread(GROUP/'design.json')['clips']
    refs={}
    peers={}
    meta={}
    from events import profile
    from extract import FRAME
    z=np.load(FRAME)
    for c in COMPLETE:
        refs[c]=dict(ref=raw[c]['ref'],overlaps=0)
        meta[c]=dict(dataset={'Z':'zf','B':'bf','C':'canary'}[c[0]],bird=d[c]['bird'])
        times=trial[c]['bounds']
        peers[c]={m:dict(units=source[c][old]['units'],bad=source[c][old]['bad'],
                      ended=True,proposals=len(times)) for m,old in [('single','restored'),('ward','energy_ward')]}
        peers[c]['ward_three']=dict(units=profile(z[c],times,3),bad=[],ended=True,proposals=len(times))
    return COMPLETE,refs,meta,peers


def validation_rows():
    inputs=jread(NEW/'calls.json')
    extra=jread(ROOT/'song_internal/units.json')
    peers={}
    for c,rows in inputs.items():
        baseline=extra[c]['input/ward_three']
        peers[c]=dict(single=rows['honest'],ward=rows['ward'],
                     ward_three=dict(units=baseline,proposals=len(baseline),bad=[],ended=True))
    return list(inputs),jread(NEW/'reference.json')['clips'],dataset(),peers


def main():
    deps=[F/'decisions.sha256',ROOT/'song_internal/units.sha256',NEW/'grade-audit.sha256']
    for p in deps:
        check(p)
    data=jread(F/'decisions.json')
    summaries={}
    rows=[]
    for part,fn in [('development',pilot_rows),('validation',validation_rows)]:
        k,ref,meta,peers=fn()
        out,summary=scores(k,data,ref,meta,peers)
        summaries[part]=summary
        rows.extend(dict(phase=part,**r) for r in out)
        print(part)
        for a,g in summary['groups']['all'].items():
            print(a,g['totals']['n_units'],g['totals']['beyond'],
                  {t:round(g['means'][t],4) if g['means'][t] is not None else None for t in ('joint_f1','ari','strict_joint')})
        for key in ['ordered-constant','ordered-mixed','ordered-random','limited-limited_constant']:
            print(key,summary['contrasts']['joint_f1'][key])
    save(F/'summary.json',summaries)
    csvout(F/'graded.csv',rows)
    freeze(F/'scores.sha256',[*deps,F/'summary.json',F/'graded.csv'])


if __name__=='__main__':
    main()
