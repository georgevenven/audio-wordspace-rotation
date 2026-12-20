"""Strictly decode the fixed response format. Do not use the benchmark key."""
from pathlib import Path
from hashlib import sha256
import json,csv,sys,re,unicodedata
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from batches import ARMS,TASKS,generate,read
NAMES={'songA':'song_d','songB':'song_c','songAB':'song_both','perchA':'perch_d','perchB':'perch_c','perchAB':'perch_both','melAB':'mel_both','directraw':'direct'}
KEYS={k:NAMES[a+b] for k,(a,b) in ARMS.items()}
def check(f):
    for line in (ROOT/f).read_text().splitlines():
        h,p=line.split('  ',1)
        if sha256((ROOT/p).read_bytes()).hexdigest()!=h:raise ValueError(p+' changed')
def decode(response):
    out={}
    for s in response.splitlines():
        s=''.join(c for c in unicodedata.normalize('NFKC',s) if unicodedata.category(c)!='Cf').strip()
        if not s or s.startswith('```'):continue
        r=re.fullmatch(r'([0-9]{1,2})\s*[:.)-]?\s+([0-9 ]+)',s)
        if r is None:raise ValueError(s)
        i=int(r[1]);w=re.sub(r'\s','',r[2])
        assert i not in out and 1<=i<=48
        out[i]=[int(c) for c in w] if len(w)==10 else [-1]*10
    return np.array([v for n in range(1,49) for v in out.get(n,[-1]*10)])
def main():
    check('locked.sha256');check('responses.sha256')
    questions=read(ROOT/'manifest.json')
    facts=read(ROOT/'facts.json')
    prompts=generate()
    cols={}
    for tag,method in KEYS.items():
        assert (ROOT/'inputs'/(tag+'.txt')).read_text()==prompts[tag]
        v=decode((ROOT/'responses'/(tag+'.txt')).read_text())
        print(tag,method,'valid',int((v>=0).sum()),'of',len(v))
        cols[method]=v
    rows=[]
    for i,q in enumerate(questions):
        assert q['task']==TASKS[i//120]
        r=dict(**q)
        for k,v in cols.items():
            digit=int(v[i])
            r[k+'_rating']=digit
            r[k]=int(digit>=5) if digit>=0 else -1
        if i<240:
            high=facts[i]['direct'][1]>=2000
            r['pitch']=int(not facts[i]['silent'] and high==(i<120))
        else:r['pitch']=''
        rows.append(r)
    with (ROOT/'blind.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
