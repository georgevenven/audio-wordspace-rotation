"""The narrow flag has a fixed linguistic definition and never inspects model errors."""
import re
import unicodedata
import csv
from fetch import *

DB=r'(?<!\d)-\s*3(?:[.,]0+)?\s*d\s*b(?:fs)?\b'
NORM=r'\bnormali[sz](?:e|ed|ing|ation)\b'
SEP=r'[\s:;,\-.()]*'
PAIR=re.compile(rf'(?:{DB}{SEP}{NORM}|{NORM}{SEP}(?:(?:peak|to|at|level|of){SEP}){{0,4}}{DB})',re.I)
RATIO=re.compile(r'\b(?:w?\s*s\s*[./]?\s*n\s*[./]?\s*r|signal[\s\-]*to[\s\-]*noise|s\s*/\s*n|signal[\s/]*noise)\b',re.I)


def process(note):
    clean=unicodedata.normalize('NFKC',note).replace('−','-').replace('–','-')
    return bool(PAIR.search(clean)),bool(RATIO.search(clean))


def main():
    check(A/'provenance.sha256')
    data=subjects();records=archived()
    ledger={q['id']:q for q in csv.DictReader((I/'level_scored.csv').open()) if q['task']==TASK}
    discovery=sorted([x for x,q in ledger.items() if float(q['gold'])==-3],key=lambda x:rank(SEED,x))[:6]
    idx={}
    for code,x in data.items():
        r=records.get(code)
        label=float(ledger[x['id']]['gold'])
        assert ledger[x['id']]['audio']==x['audio']
        paired,snr=process(r['note']) if r else (False,False)
        flag=label==-3 and paired and not snr
        idx[code]={**x,'xc':code,'gbif':API+'/occurrence/'+str(r['gbif']) if r else '',
                   'target_dB':label,'found':int(bool(r)),'normalization':int(paired),'mentions_snr':int(snr),
                   'flag':int(flag),'discovery':int(x['id'] in discovery)}
    assert all(q['flag'] for q in idx.values() if q['discovery'])
    dest=A/'flags.csv'
    with dest.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(next(iter(idx.values()))))
        w.writeheader();w.writerows([idx[k] for k in sorted(idx)])
    freeze(A/'flags.sha256',[Path(__file__),A/'provenance.sha256',dest,I/'level_scores.sha256'])
    for label in [True,False]:
        group=[q for q in idx.values() if (q['target_dB']==-3)==label]
        print('minus three',label,len(group),{k:sum(q[k] for q in group)
              for k in ['found','normalization','mentions_snr','flag','discovery']})


if __name__=='__main__':main()

