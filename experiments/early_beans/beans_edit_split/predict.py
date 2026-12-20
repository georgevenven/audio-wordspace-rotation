"""Verify the locked files, then decode saved ratings without opening the answer key."""
from pathlib import Path
from hashlib import sha256
import csv
import json
import re
import unicodedata

ROOT=Path(__file__).resolve().parent
OLD_METHODS=['perch_all','song_all','direct']

def read(file):
    return json.loads((ROOT/file).read_text())

def verify(file):
    for line in (ROOT/file).read_text().splitlines():
        digest,name=line.split('  ',1)
        if sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Checksum mismatch for '+name)

def decode(path):
    text=(ROOT/path).read_text()
    data={}
    for line in text.splitlines():
        clean=''.join(x for x in unicodedata.normalize('NFKC',line) if unicodedata.category(x)!='Cf').strip()
        if not clean or clean.startswith('```'):
            continue
        m=re.fullmatch(r'([0-9]{1,2})\s*[:.)-]?\s+([0-9 ]+)',clean)
        if m is None:
            raise ValueError((path,line))
        idx=int(m[1])
        digits=m[2].replace(' ','')
        if not 1<=idx<=48 or idx in data or len(digits)!=10:
            raise ValueError((path,line))
        data[idx]=[int(x) for x in digits]
    if len(data)!=48:
        raise ValueError((path,'missing groups'))
    return [v for i in range(1,49) for v in data[i]]

def save(name,rows):
    with (ROOT/name).open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)

def main():
    verify('locked.sha256')
    verify('replies.sha256')
    table=read('evidence.json')
    cols={}
    batches=read('batches.json')
    audit=read('audit.json')
    assert len(table)==480 and len(batches)==len(audit)==8
    for tag,info in batches.items():
        a=audit[tag]
        assert a['model']=='gpt-6.3-astra' and a['reasoning']=='low' and a['tier']=='default'
        assert a['status']=='completed' and a['intact'] and a['reply_matches'] and a['request_matches']
        assert a['runs']==a['commands']==1 and a['other_tools']==0
        cols[info['method']]=decode('responses/'+tag+'.txt')
    for m in OLD_METHODS:
        cols[m]=decode('previous/'+m+'_reply.txt')
    print('Valid ratings',[(k,len(v)) for k,v in cols.items()])
    out=[]
    for i,r in enumerate(table):
        row=dict(id=r['id'],task=r['task'],path=r['path'])
        for m,values in cols.items():
            row[m+'_rating']=values[i]
            row[m]=int(values[i]>=5)
        out.append(row)
    save('blind.csv',out)
if __name__=='__main__':
    main()
