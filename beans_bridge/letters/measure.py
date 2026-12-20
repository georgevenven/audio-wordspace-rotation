"""Unrestricted choices on longer lists and two environmental sound encoders."""
import csv
import sys
from collections import Counter
from string import ascii_uppercase

import numpy as np
from common import ROOT, check, freeze, save, jread
from transfer import existing, ARMS, F, many, Vocabulary
from metrics import csvout, boot_means


def outcomes(study):
    check(F/(study+'.sha256'))
    source = existing(F/(study+'.jsonl'))
    if study=='species':
        check(ROOT/'many/scores.sha256')
        prior = many.stored()
        with Vocabulary() as vocab:
            next_letter = {n:vocab.token(' '+ascii_uppercase[n]) for n in (4,8,16)}
        base = list(csv.DictReader((ROOT/'many/scored.csv').open()))
    else:
        check(ROOT/'replica/esc-scores.sha256')
        margin = jread(ROOT/'replica/audit.json')['domains']['esc']
        base = list(csv.DictReader((ROOT/'replica/esc-scored.csv').open()))
    for row in base:
        g = row['n'] if study=='species' else row['encoder']
        item = row['id']
        x = source.pop((g,item))
        n = x['n']
        y = int(row['truth'])
        choice = int(row['nearest'])
        assert 0<=y<n and 0<=choice<n
        if study=='species':
            old = prior[item]['arms']['rigid']
            first = old['free']
            cont = old['first_token']==next_letter[n]
            constrained = int(np.argmax(old['logits']))
            gap = float(row['gap'])
        else:
            old = x['original']
            first = old['prediction']
            cont = old['piece']==' E'
            constrained = old['forced']
            gap = margin[item][g]['original_gap']
        assert int(row['rigid'])==constrained
        result = dict(series=g,id=item,group=row['group'],truth=y,nearest=choice,n=n,gap=gap,
                      original_first=first,original_forced=constrained,original_continues=int(cont),
                      original_mass=old['mass'])
        for tag in ARMS:
            q = x[tag]
            assert len(q['logits'])==len(set(q['order']))==n
            assert q['forced']==np.argmax(q['logits'])
            p = q['prediction']
            assert -1<=p<n
            if p!=-1:
                assert q['top']==q['choices'][p] and p==q['forced']
                assert q['piece'].strip()==q['order'][p]
            result.update({tag+'_first':p, tag+'_forced':q['forced'], tag+'_mass':q['mass'],tag+'_order':q['order']})
        assert all(x[t]['slot_sha']==x['rigid']['slot_sha'] for t in ('rebinding','user'))
        order, shifted = x['rigid']['order'], x['rebinding']['order']
        assert all((ord(a)-65+1)%n==ord(b)-65 for a,b in zip(order,shifted))
        yield result
    assert not source


def summarize(rows):
    def col(t):
        return np.array([r[t] for r in rows])
    n=rows[0]['n']
    y=col('truth')
    nn=col('nearest')
    score = dict(cosine=nn==y, continuation=col('original_continues'))
    for name in ['original',*ARMS]:
        p = col(name+'_first')
        forced = col(name+'_forced')
        score[name+'_valid']=p>=0
        score[name+'_correct']=p==y
        score[name+'_agreement']=p==nn
        score[name+'_forced_correct']=forced==y
        score[name+'_forced_agreement']=forced==nn
        score[name+'_mass']=col(name+'_mass')
    score.update(stable_choice=(col('rigid_first')==col('rebinding_first')) & score['rigid_valid'],
                 both_correct=score['rigid_correct'] & score['rebinding_correct'])
    for name in ['original','user','random','broken','rebinding']:
        for metric in ('correct','agreement','valid','forced_correct','forced_agreement'):
            score['over_'+name+'_'+metric]=score['rigid_'+metric].astype(int)-score[name+'_'+metric].astype(int)
    score['over_cosine']=score['rigid_correct'].astype(int)-score['cosine'].astype(int)
    groups = col('group')
    values = np.column_stack(list(score.values())).astype(float)
    assert np.isfinite(values).all()
    _,idx = np.unique(groups,return_inverse=True)
    counts = np.bincount(idx)
    b = boot_means(values,groups,seed=947021)
    ci = np.quantile(b,[.025,.975],axis=0)
    measures = {}
    for j,k in enumerate(score):
        x = values[:,j]
        macro = np.mean(np.bincount(idx,weights=x)/counts)
        measures[k]=dict(mean=float(x.mean()),ci95=ci[:,j].tolist(),equal_weight=float(macro))
        if not k.endswith('_mass'):
            measures[k].update(total=int(x.sum()),plus=int((x>0).sum()),minus=int((x<0).sum()))
    by_gap=[]
    for segment in np.array_split(np.argsort(col('gap'),kind='stable'),4):
        by_gap.append(dict(low=float(col('gap')[segment[0]]),high=float(col('gap')[segment[-1]]),
            count=len(segment),means={k:float(x[segment].mean()) for k,x in score.items()
                  if k in ['rigid_agreement','random_agreement','user_agreement','broken_agreement',
                           'original_agreement','rigid_correct','cosine']}))
    return dict(n=len(rows),width=n,groups=len(counts),metrics=measures,by_gap=by_gap)


def main(study):
    table = list(outcomes(study))
    out = {}
    for k in sorted({r['series'] for r in table}):
        rows = [r for r in table if r['series']==k]
        report = summarize(rows)
        out[k]=report
        print(study,k,len(rows),{key:round(report['metrics'][key]['mean'],4) for key in
             ['continuation','original_agreement','rigid_valid','rigid_agreement','user_agreement',
              'random_agreement','broken_agreement','rigid_correct','cosine','stable_choice']})
    score = F/(study+'-scores.json')
    path = F/(study+'-paired.csv')
    save(score,out)
    csvout(path,table)
    dep = 'many/scores.sha256' if study=='species' else 'replica/esc-scores.sha256'
    freeze(F/(study+'-scores.sha256'),[score,path,F/(study+'.sha256'),ROOT/dep,ROOT/'metrics.py'])


if __name__=='__main__':
    main(sys.argv[1])
