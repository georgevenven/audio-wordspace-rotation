"""Full-table geometry checks. This script never reads annotations or Glimmer replies."""
from collections import defaultdict
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits
from metrics import csvout
from scan import (ROOT, F, NEW, COMPLETE, MODEL, ARMS, ROWS, CHUNK, N_THREADS, WIDTH, WORDS, H,
                  gguf, freeze, check, jread, save, hashfile, signals, norm64, clips)

MARGIN = .001


def collect(records):
    for c, measurement in records.items():
        path = F/(c+'.npz')
        assert hashfile(path)==measurement['sha']
        with np.load(path) as data:
            for kind in ARMS:
                x = {k[len(kind)+1:]:data[k] for k in data.files if k.startswith(kind+'_')}
                yield c, kind, x, np.asarray(measurement['words'],int)


def verify(records):
    """Check small bank-vs-nonbank margins and small winner gaps from the dequantized table."""
    rows, keys, choices, members = [], [], [], []
    last = None
    for c, kind, x, bank in collect(records):
        if c != last:
            signal = signals(c)[4]
            last = c
        available = np.isin(x['id'],bank)
        difference = np.where(available,x['gap'],x['cosine']-x['word_cosine'])
        at_risk = (difference<MARGIN) | (x['gap']<5.e-6)
        at_risk[records[c]['checks'][kind]['rows']] = True
        index = np.flatnonzero(at_risk)
        rows.append(signal[kind][index])
        keys.extend((c,kind,int(i)) for i in index)
        choices.extend(x['id'][index].tolist())
        members.extend(available[index].tolist())
    x = np.concatenate(rows).astype(float)
    x /= norm64(x)[:,None]
    assert len(x)==len(keys) and x.shape[1]==WIDTH
    print('Checking',len(x),'rows at double precision')
    file = gguf.GGUFReader(str(ROOT/'models'/MODEL))
    matrix = next(t for t in file.tensors if t.name=='token_embd.weight')
    top = np.full(len(x),-np.inf)
    decision = np.full(len(x),-1,int)
    for i in range(0,ROWS,CHUNK):
        z = gguf.dequantize(matrix.data[i:i+CHUNK],matrix.tensor_type).astype(float)
        d = norm64(z)
        assert (d>0).all()
        a = x @ z.T / d[None,:]
        j = a.argmax(1)
        scores = a[np.arange(len(x)),j]
        new = scores>top
        decision[new] = j[new]+i
        top[new] = scores[new]
    changed = []
    categories = np.isin(decision,bank)
    for i in np.flatnonzero(decision!=choices):
        changed.append(dict(clip=keys[i][0], arm=keys[i][1], index=keys[i][2],
                            scanned=choices[i], strict=int(decision[i]),
                            bank_changed=bool(categories[i]!=members[i])))
    checks = dict(verified=len(x), difference_threshold=MARGIN, changes=changed,
                  changes_membership=sum(v['bank_changed'] for v in changed))
    print('Nearest disagreements',len(changed),'bank disagreements',checks['changes_membership'])
    return checks


def summarize(records):
    table = []
    changes = []
    for c, kind, x, bank in collect(records):
        section = 'development' if c in COMPLETE else 'validation'
        target = x['target']
        ids = x['id']
        flags = np.isin(ids,bank)
        k = np.arange(len(ids))
        assert np.array_equal(np.flatnonzero(target>=0),np.sort(records[c]['assigned']))
        for name,mask in [('all',k<1000),('anchors',target>=0),('other',(k<1000)&(target<0)),('means',k>=1000)]:
            chosen = ids[mask]
            ac = x['target_cosine'][mask]
            if not mask.any():
                continue
            table.append(dict(phase=section, species=c[0], clip=c, frame=kind, portion=name,
                n=len(chosen), inside=int(flags[mask].sum()), unique=len(np.unique(chosen)),
                assigned=int(sum(chosen==target[mask])) if name=='anchors' else None,
                assigned_cos=float(ac.mean()) if name=='anchors' else None,
                rank=float(np.median(x['word_rank'][mask])),
                mean_cos=float(np.mean(x['cosine'][mask],dtype=float)),
                span=float(x['span2'][mask].mean()), scale=float(x['ratio'][mask].mean()),
                near=int(np.sum(x['gap'][mask]<5.e-6)),
                changes=int(np.sum(np.diff(chosen)!=0)) if name=='all' else None))
        if kind=='full':
            source = signals(c)[4]['full'][:1000].astype(float)
            u = source/norm64(source)[:,None]
            # Minimum squared error of replacing a direction by one common vector per token.
            unique,index,count = np.unique(ids[:1000],return_inverse=True,return_counts=True)
            acc = np.zeros((len(unique),u.shape[1]))
            np.add.at(acc,index.ravel(),u)
            means = acc/count[:,None]
            sse = float(np.sum((u-means[index.ravel()])**2))
            tss = float(np.sum((u-u.mean(0))**2))
            pairs = int(np.sum(count*(count-1))//2)
            avg = float(np.sum(acc*acc)-len(u))/(2*pairs) if pairs else None
            adjacent = np.flatnonzero(np.diff(ids[:1000])==0)
            changes.append(dict(phase=section,clip=c, same_pairs=pairs, cosine=avg, residual=sse/tss,
                                adjacent=len(adjacent), identical=int(sum(
                                np.all(source[adjacent]==source[adjacent+1],axis=1)))))
    info = {}
    for name in ('development','validation','both'):
        info[name] = {}
        selected = {k:r for k,r in records.items() if name=='both' or (k in COMPLETE)==(name=='development')}
        if not selected:
            continue
        for kind in ARMS:
            data = {}
            for tag in ('all','anchors','other','means'):
                rows = [x for x in table if x['frame']==kind and x['portion']==tag and x['clip'] in selected]
                totals = {k:sum(r[k] for r in rows if r[k] is not None)
                          for k in ('n','inside','assigned','changes','near')}
                for k in ('mean_cos','assigned_cos','span','scale'):
                    totals[k] = (float(np.average([r[k] for r in rows], weights=[r['n'] for r in rows]))
                                 if rows and rows[0][k] is not None else None)
                totals['mean_distinct'] = float(np.mean([r['unique'] for r in rows]))
                totals['all_in_bank'] = sum(r['inside']==r['n'] for r in rows)
                if tag=='all':
                    totals['mean_run_frames'] = totals['n']/(len(rows)+totals['changes'])
                data[tag] = totals
            data['angles'] = {k:max(r['angles'][kind][k] for r in selected.values())
                              for k in ('cosine','distance','length')}
            data['pairs'] = len(selected)*499500
            info[name][kind] = data
        repeat = [r for r in changes if r['clip'] in selected]
        info[name]['loss'] = dict(adjacent=sum(r['adjacent'] for r in repeat),
            identical=sum(r['identical'] for r in repeat),
            residual=float(np.mean([r['residual'] for r in repeat])),
            cosine=float(np.average([r['cosine'] for r in repeat],weights=[r['same_pairs'] for r in repeat])))
        for arm in ARMS:
            record = info[name][arm]
            x = record['all']
            print(name,arm,'full-bank',x['inside'], '/', x['n'],'assigned',record['anchors']['assigned'],
                  'cos',round(x['mean_cos'],4),'in span',round(x['span'],4),
                  'run',round(x['mean_run_frames'],2),'means',record['means']['inside'], '/',record['means']['n'])
        print('loss',info[name]['loss'])
    return table,changes,info


def main():
    if 'pilot' in sys.argv:
        data = jread(F/'measurements.json')
        summarize({c:data[c] for c in COMPLETE})
        return
    check(F/'measurements.sha256')
    data = jread(F/'measurements.json')
    assert list(data)==clips()
    start = time.time()
    rows, repeat, statistics = summarize(data)
    statistics['numeric_check'] = verify(data)
    changed = statistics['numeric_check']['changes']
    if changed:
        print('Numerical detail',str(changed)[:500])
    p,q,r = F/'table.csv',F/'variation.csv',F/'geometry.json'
    csvout(p,rows)
    csvout(q,repeat)
    save(r,statistics)
    freeze(F/'geometry.sha256',[p,q,r,F/'measurements.sha256',F/'statistics_bank.py'])
    print('Completed in',round(time.time()-start,1),'seconds')


if __name__ == '__main__':
    with threadpool_limits(limits=N_THREADS):
        main()
