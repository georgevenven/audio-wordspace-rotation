"""Compare binding intervention effects with the exact receiver fixed."""
import csv
import numpy as np

from common import ROOT, check, freeze, save
from metrics import boot_means, csvout
from transfer_sites import F, existing, GROUPS, FRAMES, SITES


def effects(item,n,y):
    old = item['order']
    new = item['alt']
    m = old.index(new[n])
    assert m!=n and (ord(old[m])-ord(old[n]))%4==1
    scores = item['scores']
    def contrast(key):
        logits = scores[key]['logits']
        return logits[m]-logits[n]
    def binding(prefix,source,receiver):
        diff = contrast(source)-contrast(receiver)
        p = scores[source]
        b = scores[receiver]
        terms[prefix+'/effect'] = diff
        terms[prefix+'/new'] = int(p['first']==m)
        terms[prefix+'/switch'] = int(p['first']==m and b['first']!=m)
        terms[prefix+'/original'] = int(p['first']==n)
        terms[prefix+'/mass'] = p['mass']
        return diff
    terms = {}
    for frame in FRAMES:
        base = scores[frame]
        other = 'rigid' if frame=='random' else 'random'
        terms[frame+'/match']=int(base['first']==n)
        terms[frame+'/truth']=int(base['first']==y)
        binding(frame+'/all',frame+'_shift',frame)
        binding(frame+'/full_query',frame+'_full_query',frame)
        for group in GROUPS:
            for site in SITES:
                tag = '/'.join((frame,group,site))
                delta = binding(tag,tag,frame)
                if site in ('query','last'):
                    path = tag+'/'+other
                    diff = binding(tag+'/cross',path+'_shift',path)
                    terms[tag+'/increment'] = diff-delta
                    for k,target in (('nearest',n),('task',y)):
                        terms[tag+'/'+k] = int(scores[path]['first']==target)-int(base['first']==target)
            query = terms[f'{frame}/{group}/query/effect']
            last = terms[f'{frame}/{group}/last/effect']
            terms[f'{frame}/{group}/query_minus_last'] = query-last
            terms[f'{frame}/{group}/including_query'] = (terms[f'{frame}/{group}/both/effect']-
                                                          terms[f'{frame}/{group}/after/effect'])
        for site in SITES:
            for group in ('matched','mass'):
                left = f'{frame}/selected/{site}'
                right = f'{frame}/{group}/{site}'
                for target in ('effect','increment','nearest'):
                    if left+'/'+target in terms:
                        terms[left+'/over_'+group+'/'+target] = terms[left+'/'+target]-terms[right+'/'+target]
    for group in GROUPS:
        for site in SITES:
            k = f'{group}/{site}/effect'
            terms['rigid_minus_random/'+k] = terms['rigid/'+k]-terms['random/'+k]
    return terms


def describe(items):
    columns = list(items[0]['measures'])
    data = np.array([[r['measures'][a] for a in columns] for r in items],float)
    assert np.isfinite(data).all()
    groups = [r['group'] for r in items]
    boot = boot_means(data,groups,seed=716352)
    lo,hi = np.quantile(boot,[.025,.975],axis=0)
    return dict(n=len(items),groups=len(set(groups)),metrics={
        k:dict(mean=float(x),ci95=[float(a),float(b)])
        for k,x,a,b in zip(columns,data.mean(axis=0),lo,hi,strict=True)})


def main():
    check(F/'outputs.sha256')
    check(ROOT/'question/scores.sha256')
    source = existing(F/'outputs.jsonl')
    assert len(source)==640
    checks = {k:max(v['checks'][k] for v in source.values()) for k in next(iter(source.values()))['checks']}
    print('maximum errors',checks)
    table = []
    with (ROOT/'question/paired.csv').open() as f:
        for q in csv.DictReader(f):
            if q['encoder']!='pooled':
                continue
            k = q['domain'],q['id']
            r = source.pop(k)
            assert r['scores']['random']['first']==int(q['random'])
            assert r['scores']['rigid']['first']==int(q['rigid'])
            truth,nearest=int(q['truth']),int(q['nearest'])
            table.append(dict(domain=k[0],id=k[1],group=q['group'],duplicate=int(q['duplicate']),
                 truth=truth,nearest=nearest,measures=effects(r,nearest,truth)))
    assert not source and len(table)==640
    queries = [r for r in table if r['domain']!='zebra']
    parts = dict(paper=queries,distinct=[r for r in queries if not r['duplicate']])
    parts.update({k:[r for r in table if r['domain']==k] for k in ('crow','otter','unseen','zebra')})
    assert [len(a) for a in parts.values()]==[600,598,200,200,200,40]
    results = dict(max_errors=checks,sets={})
    for name,items in parts.items():
        t = describe(items)
        results['sets'][name] = t
        print(name,{k:round(v['mean'],4) for k,v in t['metrics'].items() if
            k in ('rigid/selected/query/effect','rigid/selected/query/over_matched/effect',
                  'rigid/selected/last/effect','rigid/all/effect','random/selected/query/increment')})
    csvout(F/'paired.csv',[{**{k:v for k,v in r.items() if k!='measures'},**r['measures']} for r in table])
    save(F/'scores.json',results)
    freeze(F/'scores.sha256',[F/'outputs.sha256',F/'scores.json',F/'paired.csv',ROOT/'question/scores.sha256'])


if __name__=='__main__':
    main()
