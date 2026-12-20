"""Strict first-response decoding. No labels, fitted mappings or benchmark answers."""
from hashlib import sha256
from pathlib import Path
import csv
import re
import json
import sys
import unicodedata

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from batches import ARMS,prompt,STANDARD

def read(file):
    return json.loads((ROOT/file).read_text())

def writecsv(file,rows):
    with (ROOT/file).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def check(name):
    for line in (ROOT/name).read_text().splitlines():
        h,path=line.split('  ',1)
        if sha256((ROOT/path).read_bytes()).hexdigest()!=h:
            raise ValueError('File changed: '+path)

def decode(text,info):
    blocks={}
    for raw in text.splitlines():
        row=''.join(c for c in unicodedata.normalize('NFKC',raw) if unicodedata.category(c)!='Cf').strip()
        if not row or row.startswith('```'):
            continue
        m=re.fullmatch(r'([0-9]{1,2})[.):-]?\s+([0-9\s]+)',row)
        if not m:
            raise ValueError(raw)
        group=int(m[1])
        entries=m[2].split()
        assert 1<=group<=27 and group not in blocks and len(entries)==10,(group,len(entries))
        blocks[group]=entries
    assert len(blocks)==27
    ranks=['']*270
    for i,p in enumerate(info['order']):
        word=blocks[1+i//10][i%10]
        translated=''.join(str(STANDARD.index(info['codes'][int(c)-1])+1) if c in '123' else '0' for c in word)
        ranks[p]=translated
    return ranks

def main():
    check('locked.sha256')
    check('replies.sha256')
    spec=read('batches.json')
    audits=read('audit.json')
    data=read('evidence.json')
    out=[dict(path=r['path']) for r in data]
    assert len(data)==270 and len(ARMS)==len(audits)==len(spec)==8
    for tag,arm in ARMS.items():
        s,q=prompt(data,arm)
        assert s==(ROOT/f'inputs/{tag}.txt').read_text()
        assert all(spec[tag][k]==v for k,v in q.items())
        a=audits[tag]
        assert a['intact'] and a['request_matches'] and a['reply_matches']
        assert a['model']=='gpt-6.3-astra' and a['reasoning']=='low' and a['tier']=='default'
        assert a['status']=='completed' and a['runs']==a['commands']==1 and a['other_tools']==0
        ranks=decode((ROOT/f'responses/{tag}.txt').read_text(),q)
        bad=[i+1 for i,r in enumerate(ranks) if sorted(r)!=list('123')]
        print(tag,q['method'],len(ranks),'incomplete rankings',bad)
        for row,rank in zip(out,ranks,strict=True):
            row[q['method']]=rank
    writecsv('blind.csv',out)
if __name__=='__main__':
    main()
