"""Post-score audit of the public SNR questions. These diagnostics never enter an input builder."""
from metrics import *
from snr import MCQ,REG
import re
import math


def signed(text):
    tag=re.search(r'\(SNR (.+) dB\)',text).group(1).removeprefix('between ')
    if '–' in tag:
        low,high=map(int,tag.split('–'))
        return low,high
    op,v=tag.split()
    n=int(v)
    if op in ['<','≤']:return -math.inf,n-int(op=='<')
    if op in ['>','≥']:return n+int(op=='>'),math.inf
    raise ValueError(text)


def check_bounds(row):
    choices=question_options(row)
    bins={k.upper():signed(v) for k,v in choices.items()}
    assert len(bins)==4 and all(a<=b for a,b in bins.values())
    return bins


def group(rows):
    def summary(subset):
        result=dict(n=len(subset))
        for k in ['weighted','unweighted','inverse_broadband','inverse_weighted','mel_broadband']:
            e=np.array([abs(float(x[k])-float(x['gold'])) for x in subset])
            result[k]=dict(mae=float(e.mean()),sum=float(e.sum()))
        return result
    values=Counter(float(r['gold']) for r in rows)
    mode=values.most_common(1)[0][0]
    return dict(n=len(rows),mode=mode,frequency=sorted(values.items()),all=summary(rows),
        at_mode=summary([r for r in rows if float(r['gold'])==mode]),
        other=summary([r for r in rows if float(r['gold'])!=mode]))


def main():
    check(I/'level_scores.sha256');check(I/'snr_locked.sha256')
    rows=list(csv.DictReader((I/'level_scored.csv').open()))
    reg={r['audio']:r for r in rows if r['task']==REG}
    cat={r['id']:r for r in rows if r['task']==MCQ}
    assert len(reg)==397 and len(cat)==607
    meters=jread(I/'snr_measures.json')
    latent=jread(I/'level_measurements.json')
    original={r['id']:r for r in csv.DictReader((I/'snr_scored.csv').open()) if r['task']==MCQ}
    matches=[];issues=[];ambiguous=[];signed_rows=[];moved=[]
    for r in jread(D/(MCQ+'.json')):
        k=r['id'];q=cat[k]
        bins=check_bounds(r)
        hd=q['audio']
        if '-5 dB' in r['question'] or '-5–' in r['question']:signed_rows.append(k)
        # All estimates in these studies are integers. Check the coverage of each integer separately.
        def possible(v):return [m for m,(a,b) in bins.items() if a<=v<=b]
        invalid=[v for v in range(-100,101) if len(possible(v))!=1]
        if invalid:ambiguous.append(dict(id=k,anomalies=invalid))
        joined={**original[k],**q}
        values=meters[hd].copy()
        for view,measurement in latent[hd].items():
            for m in ['weighted','broadband']:
                values[view+'_'+m]=measurement[m]
        for m,x in values.items():
            candidates=possible(x)
            if joined[m] not in candidates:
                moved.append(dict(id=k,method=m,old=joined[m],value=x,candidates=candidates))
        if hd not in reg:continue
        y=float(reg[hd]['gold'])
        result=dict(id=k,audio=hd,regression_id=reg[hd]['id'],regression=y,
                    chosen=q['gold'],bin=question_options(r)[q['gold'].lower()])
        matches.append(result)
        if q['gold'] not in possible(y):issues.append(result)
    report=group(list(reg.values()))
    overlapping=set(x['audio'] for x in matches)
    report.update(paired=len(matches),paired_files=len(overlapping),incompatible=issues,
        signed_options=signed_rows,ambiguous=ambiguous,revised_choices=moved,
        num_only=group([r for k,r in reg.items() if k not in overlapping]),
        shared=group([r for k,r in reg.items() if k in overlapping]))
    save(I/'consistency.json',report)
    csvout(I/'paired_snr_targets.csv',matches)
    freeze(I/'consistency.sha256',[I/'level_scores.sha256',I/'snr_locked.sha256',I/'snr_measures.json',
            I/'consistency.json',I/'paired_snr_targets.csv',Path(__file__)])
    print('paired',len(matches),'incompatible',len(issues),'signed rows',len(signed_rows),
          'overlaps/gaps',len(ambiguous),'revised candidates',len(moved))
    print('mode',report['mode'])
    for k in ['all','at_mode','other']:print(k,report[k]['n'],report[k]['weighted'])


if __name__=='__main__':main()

