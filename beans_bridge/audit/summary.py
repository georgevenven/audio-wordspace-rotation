"""Audit meaning and partition already-locked predictions. No model runs or parameter changes here."""
from extra import *
from recheck import determine,validate,TYPES
from metrics import csvout,boot_means,interval
import csv
import numpy as np


def estimate(group,reg):
    items=[q for q in group if (q['task']==TASK)==reg]
    if not items:return dict(n=0)
    names=['weighted','unweighted','decoder_broadband','inverse_broadband','inverse_weighted','mel_broadband']
    if reg:
        y=np.array([float(q['gold']) for q in items])
        x=np.array([[float(q[k]) for k in names] for q in items])
        z=abs(y[:,None]-x)
    else:
        names.extend(['lm_meter','lm_decoder'])
        z=np.array([[q['gold']==q[k] for k in names] for q in items],float)
    groups=[q['audio'] for q in items]
    b=boot_means(z,groups)
    return dict(n=len(items),recordings=len(set(groups)),metric='MAE (dB)' if reg else 'accuracy',
                comparisons={k:dict(score=float(z[:,j].mean()),numerator=float(z[:,j].sum()),
                    ci95=interval(b[:,j])) for j,k in enumerate(names)})


def analyze():
    for path in [A/'flags.sha256',A/'all_sources.sha256',I/'level_scores.sha256',I/'consistency.sha256']:check(path)
    statements=jread(A/'all_sources.json')
    ledger={q['id']:q for q in csv.DictReader((I/'level_scored.csv').open())}
    raw={q['id']:q for q in csv.DictReader((I/'snr_scored.csv').open())}
    early={q['xc']:q for q in csv.DictReader((A/'flags.csv').open())}
    primary=jread(I/'snr_scores.json')
    for k,q in ledger.items():
        base=raw[k]
        assert q['gold']==base['gold'] and q['audio']==base['audio']
        for m in ['lm_meter','lm_decoder']:
            if m in base:q[m]=base[m]
    notes=extra()
    files=linked();rows=[];outputs=[];notes_in={}
    ambiguous={v['id'] for v in jread(I/'consistency.json')['ambiguous']}
    contrary={v['id'] for v in jread(I/'consistency.json')['incompatible']}
    for code,k in sorted(files.items()):
        data=notes[code]
        assert H(data['note'])==statements[code]['digest']
        query=k['regression'][0] if k['regression'] else ''
        assert len(k['regression'])<=1
        target=float(ledger[query]['gold']) if query else None
        reason=determine(data['note'],target)
        if query:
            assert bool(int(early[code]['flag']))==(reason=='normalization_minus3')
        found=dict(xc=code,source=k['source'],gbif_id=str(data['gbif']),gbif=API+'/occurrence/'+str(data['gbif']),
                   dataset=data['dataset'],note_sha256=data['digest'],audio=k['audio'],meaning=reason,
                   target_db=target,regression_id=query,mcq_count=len(k['mcq']),
                   mcq_ids=' '.join(sorted(k['mcq'])),discovery=early[code]['discovery'] if query else '0')
        rows.append(found)
        notes_in[k['audio']]=reason
        for i in sorted(k['regression']+k['mcq']):
            d=ledger[i]
            assert d['audio']==k['audio']
            outputs.append(dict(task=d['task'],id=i,xc=code,meaning=reason,audio=k['audio'],reference=d['gold'],
                paired_regression_db=target,options_incomplete_or_overlap=int(i in ambiguous),
                numeric_target_outside_reference_interval=int(i in contrary),weighted=d['weighted'],
                unweighted=d['unweighted'],inverse_broadband=d['inverse_broadband'],lm_meter=d.get('lm_meter','')))
    assert len(outputs)==len(ledger)==len({x['id'] for x in outputs})==1004
    validate(rows)
    csvout(A/'source_review.csv',rows);csvout(A/'task_rows.csv',outputs)
    summary={}
    groups={'all':TYPES,'excl_minus3':[x for x in TYPES if x!='normalization_minus3'],
            'all_normalization':TYPES[1:3],'no_explicit_snr':TYPES[1:],**{m:[m] for m in TYPES}}
    for m,include in groups.items():
        pool=[v for v in ledger.values() if notes_in[v['audio']] in include]
        subset=[q for q in outputs if q['meaning'] in include]
        sr=estimate(pool,True);cat=estimate(pool,False)
        summary[m]=dict(regression=sr,mcq=cat,
            gaps=sum(q['options_incomplete_or_overlap'] for q in subset),
            incompatible=sum(q['numeric_target_outside_reference_interval'] for q in subset))
        print(m,'reg',sr['n'],round(sr['comparisons']['weighted']['score'],3),'dB',
              'mcq',cat['n'],round(cat['comparisons']['weighted']['score'],4),'incompatible',summary[m]['incompatible'])
    for label,task in [('mcq','t1-snr-mcq'),('regression',TASK)]:
        vals=summary['all'][label]['comparisons']
        for k,v in vals.items():
            if k in primary[task]:assert abs(primary[task][k]['score']-v['score'])<1.e-9
    save(A/'summary.json',summary)
    freeze(A/'summary.sha256',[A/'source_review.csv',A/'summary.json',A/'flags.sha256',A/'task_rows.csv',
           A/'all_sources.sha256',A/'recheck.py',Path(__file__),I/'snr_scores.json',I/'consistency.sha256',ROOT/'metrics.py'])


if __name__=='__main__':analyze()

