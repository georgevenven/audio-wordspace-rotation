"""Planned case-level randomization and paired confidence intervals, plus format sensitivity."""
from collections import Counter
import csv
from itertools import combinations, permutations
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from decode import check
from prompts import read

LANGS=['song_links','mel_links','song_letters','mixed_time','mel_letters','direct','song_relabel']
LETTERS='AIM'
ARMS=['perch','energy','perch_rule','energy_rule']
PAIRS=list(combinations(range(4),2))


def csvrows(name):
    with (ROOT/name).open() as f:
        return list(csv.DictReader(f))


def quant(samples):
    return np.quantile(samples,[.025,.975]).tolist()


def exact_null(words,score):
    # Reassign four descriptions independently within each case. Keep any paired
    # presentations together. Each case has 24 equally likely permutations.
    dist=np.array([1.])
    for case in words:
        hits=[sum(sum(a==b for a,b in zip(w,p)) for w in case) for p in permutations('ABCD')]
        dist=np.convolve(dist,np.bincount(hits)/24)
    assert abs(dist.sum()-1)<1e-10
    return float(dist[score:].sum())


def paired(a,b,da,db):
    return dict(difference=float((a-b).mean()),ci95=quant(da-db),
                wins=int((a>b).sum()),losses=int((a<b).sum()))


def languages():
    lang=csvrows('language.csv')
    extra=csvrows('followup.csv')
    rel=read('relations.json')
    methods=LANGS
    n=len(lang)
    assert len(lang)==len(extra)==len(rel)==72
    rows=[dict(**d,**e) for d,e in zip(lang,extra)]
    assert all(r['case']==q['case'] for r,q in zip(rows,rel))
    src=np.array([r['source'] for r in rows])
    rng=np.random.default_rng(120412)
    blocks={k:np.where(src==k)[0] for k in ['inaturalist','xeno-canto']}
    idx=np.hstack([rng.choice(ids,size=(20000,len(ids))) for ids in blocks.values()])
    hit={k:np.array([[int(a==b) for a,b in zip(v[k],v['gold'])] for v in rows]) for k in methods}
    draws={k:h.mean(1)[idx].mean(1) for k,h in hit.items()}
    result=dict(methods={},contrasts={},reorder={})
    for k,h in hit.items():
        q=dict(n=n*4,correct=int(h.sum()),accuracy=float(h.mean()),ci95=quant(draws[k]),
               position_matches=sum(sum(a==b for a,b in zip(r[k],'ABCD')) for r in rows),
               exact_p=exact_null([[r[k]] for r in rows],int(h.sum())),
               fully_correct=int((h.sum(1)==4).sum()),by_source={s:int(h[part].sum()) for s,part in blocks.items()})
        if k.endswith('_links') or k=='song_relabel':
            enc=k.split('_')[0]
            nearest=[]
            for row,g in zip(rows,rel):
                values=[round(x*1000) for x in g[enc]['cosine']]
                assert values.count(max(values))==1
                a,b=PAIRS[int(np.argmax(values))]
                nearest.append({row[k][a],row[k][b]}=={row['gold'][a],row['gold'][b]})
            q['nearest_pair_correct']=int(sum(nearest))
        result['methods'][k]=q
    order=sorted(('song_links','song_letters'),key=lambda k:result['methods'][k]['exact_p'])
    prev=0
    for i,k in enumerate(order):
        adj=min(1.,max(prev,(2-i)*result['methods'][k]['exact_p']))
        result['methods'][k]['holm_p']=adj
        prev=adj
    for a,b in [('song_links','mel_links'),('song_letters','mixed_time'),('song_letters','mel_letters'),
                ('song_links','song_relabel'),('song_links','song_letters'),('direct','song_letters'),('direct','song_links')]:
        d=paired(hit[a],hit[b],draws[a],draws[b])
        d['same_choice']=sum(sum(x==y for x,y in zip(r[a],r[b])) for r in rows)
        result['contrasts'][a+'-'+b]=d
    a,b=hit['song_links'],hit['song_relabel']
    total=int(a.sum()+b.sum())
    result['reorder']=dict(accuracy=total/(n*8),correct=total,n=n*8,ci95=quant((draws['song_links']+draws['song_relabel'])/2),
        paired_p=exact_null([[r['song_links'],r['song_relabel']] for r in rows],total),
        follow_recording=result['contrasts']['song_links-song_relabel']['same_choice'],
        follow_position=sum(sum(u==v for u,v in zip(r['song_links'],r['same_screen'])) for r in rows),both_right=int((a*b).sum()))
    print('Description assignment, out of 288 except layout average')
    for k,d in result['methods'].items():
        print(k,d['correct'],round(100*d['accuracy'],2),np.round(np.multiply(100,d['ci95']),2),
            'exact',round(d['exact_p'],5),'Holm',d.get('holm_p','-'),'full',d['fully_correct'],'pair',d.get('nearest_pair_correct','-'))
    for k,d in result['contrasts'].items():
        print(k,np.round(100*np.array([d['difference'],*d['ci95']]),2),'won/lost',d['wins'],d['losses'])
    print('Renumbered',result['reorder'])
    return result


def strict_votes(digits):
    vals=[digits[1],digits[3],digits[0]]
    return [int(v==max(vals))/vals.count(max(vals)) for v in vals]


def letter_sensitivity(rows):
    # This secondary check treats every individually readable slot as valid.
    methods=read('assignments.json')
    relaxed=[{} for _ in rows]
    for tag,info in methods.items():
        if info['arm']!='bands':
            continue
        lines=(ROOT/'responses'/f'{tag}.txt').read_text().splitlines()
        assert len(lines)==45
        for i,line in enumerate(lines):
            gid,*pieces=line.split()
            letters=''.join(pieces)
            assert int(gid)==i+1 and len(letters)==10
            for j,x in enumerate(letters):
                ix=10*i+j
                relaxed[ix][info['methods'][ix]]=x if x in LETTERS else '?'
    for r,q in zip(rows,relaxed):
        assert set(q)=={'perch','energy'} and all(r[k]=='?' or q[k]==r[k] for k in q)
    return relaxed


def band_bootstrap(hits,y,sp,rng):
    per=[]
    for c in range(3):
        indices=np.where(y==c)[0]
        species=np.unique(sp[indices])
        matrix=np.array([np.r_[np.sum(sp==k),hits[sp==k].sum(0)] for k in species],float)
        assert matrix[:,0].sum()==len(indices)
        draws=rng.multinomial(len(species),[1/len(species)]*len(species),size=20000)
        totals=draws@matrix
        per.append(totals[:,1:]/totals[:,:1])
    return np.mean(per,axis=0)


def bands():
    data=read('bands.json')['rows']
    rows=csvrows('bands.csv')
    assert len(rows)==len(data)==450 and all(r['path']==d['path'] for r,d in zip(rows,data))
    relaxed=letter_sensitivity(rows)
    y=np.array([LETTERS.index(r['gold']) for r in rows])
    sp=np.array([r['species'] for r in rows])
    split=np.array([r['panel'] for r in rows])
    src=np.array([r['source'] for r in rows])
    rng=np.random.default_rng(220708)
    votes={}
    for k in ARMS[:2]:
        votes[k]=np.array([[int(r[k]==c) for c in LETTERS] for r in rows])
        votes[k+'_rule']=np.array([strict_votes(d[k+'_digits']) for d in data])
    hits=np.array([votes[k][np.arange(len(rows)),y] for k in ARMS]).T
    relaxed_hits=np.array([[int(q[k]==r['gold']) for k in ARMS[:2]] for r,q in zip(rows,relaxed)])
    paired_ok=np.array([all(r[k]!='?' for k in ARMS[:2]) for r in rows])
    assert np.all(hits[paired_ok,:2]==relaxed_hits[paired_ok])
    result={}
    subsets=dict(new=split=='new',previous=split=='previous',all=np.ones(len(rows),bool),
                 new_inaturalist=(split=='new')&(src=='inaturalist'),new_xeno=(split=='new')&(src=='xeno-canto'))
    for sub,mask in subsets.items():
        counts=np.bincount(y[mask],minlength=3)
        assert counts.min()==counts.max()
        b=band_bootstrap(hits[mask],y[mask],sp[mask],rng)
        normal=mask&paired_ok
        record=dict(n=int(mask.sum()),per_class=counts.tolist(),species=len(set(sp[mask])),
                    species_per_class=[len(set(sp[mask&(y==c)])) for c in range(3)],methods={})
        for j,name in enumerate(ARMS):
            cm=np.stack([votes[name][mask&(y==c)].sum(0) for c in range(3)])
            unused=counts-cm.sum(1)
            hit=hits[mask,j]
            macro=np.mean([np.mean([hits[mask&(sp==q),j].mean() for q in sorted(set(sp[mask&(y==c)]))]) for c in range(3)])
            record['methods'][name]=dict(correct=float(hit.sum()),accuracy=float(hit.mean()),ci95=quant(b[:,j]),
                confusion=cm.tolist(),recall=(cm.diagonal()/counts).tolist(),invalid=np.rint(unused).astype(int).tolist(),species_macro=float(macro))
        delta=paired(hits[mask,0],hits[mask,1],b[:,0],b[:,1])
        delta['same']=sum(int(r['perch']==r['energy']) for r,x in zip(rows,normal) if x)
        delta['different_both_incorrect']=int(normal.sum())-delta['same']-int((hits[normal,0]!=hits[normal,1]).sum())
        record['contrast']=delta
        record['rule_contrast']=dict(difference=float((hits[mask,2]-hits[mask,3]).mean()),ci95=quant(b[:,2]-b[:,3]))
        record['sensitivity']=dict(one_slot=relaxed_hits[mask].sum(0).tolist(),n_complete=int(normal.sum()),complete_pair_hits=hits[normal,:2].sum(0).astype(int).tolist())
        record['agreement_denominator']=int(normal.sum())
        result[sub]=record
        print(sub,record['n'],record['species_per_class'],np.round(hits[mask].sum(0),2),
              np.round(100*np.array([delta['difference'],*delta['ci95']]),2),delta['wins'],delta['losses'],record['sensitivity'])
    return result


if __name__=='__main__':
    for name in ['selection','locked','replies','blind','joined','relabel_plan','extra_replies']:
        check(name+'.sha256')
    summary=dict(language=languages(),band=bands())
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=1,allow_nan=False)+'\n')
