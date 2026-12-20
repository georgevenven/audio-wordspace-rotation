"""Verify input files and collect anonymized first replies without joining the answers."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import unicodedata

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from prompts import stimuli,read,ARMS


def check(file):
    for line in (ROOT/file).read_text().splitlines():
        digest,path=line.split('  ',1)
        assert sha256((ROOT/path).read_bytes()).hexdigest()==digest, path


def save_csv(file,rows):
    with (ROOT/file).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def decode(text,band):
    entries={}
    errors=[]
    n=45 if band else 72
    for line in text.splitlines():
        s=''.join(c for c in unicodedata.normalize('NFKC',line) if unicodedata.category(c)!='Cf').strip()
        if not s or s.startswith('```'):
            continue
        found=re.fullmatch(r'([0-9]{1,2})[.):-]?\s+([a-zA-Z\s]+)',s)
        if not found:
            errors.append(line)
            continue
        group=int(found[1])
        word=''.join(found[2].upper().split())
        ok=len(word)==10 and set(word)<=set('AIM') if band else sorted(word)==list('ABCD')
        if group in entries or not 1<=group<=n or not ok:
            errors.append(line)
            if group in entries:
                entries[group]=None
        else:
            entries[group]=word
    tokens=[entries.get(i) or ('?'*(10 if band else 4)) for i in range(1,n+1)]
    return (list(''.join(tokens)) if band else tokens),errors


def main():
    for name in ['selection','locked','replies']:
        check(name+'.sha256')
    batches=read('assignments.json')
    audit=read('audit.json')
    plan=read('panels.json')
    prompts,design=stimuli(plan,read('descriptions.json'))
    languages=[dict(case=g['case']) for g in plan['groups']]
    bands=[dict(path=q['path']) for q in plan['bands']]
    assert set(batches)==set(audit)==set(ARMS)
    for tag,arm in ARMS.items():
        a=audit[tag]
        assert a['model']=='gpt-6.3-astra' and a['reasoning']=='low' and a['tier']=='default'
        assert a['status']=='completed' and a['runs']==a['commands']==1 and a['other_tools']==0
        assert a['intact'] and a['request_matches'] and a['reply_matches']
        assert batches[tag]['methods']==design[tag]
        assert prompts[tag]==(ROOT/'inputs'/f'{tag}.txt').read_text()
        isband=arm[0]=='bands'
        received=(ROOT/'responses'/f'{tag}.txt').read_text()
        values,bad=decode(received,isband)
        print(tag,len(values),'invalid',sum('?' in x for x in values),'unparsed',bad)
        for row,method,v in zip(bands if isband else languages,design[tag],values,strict=True):
            assert method not in row
            row[method]=v
    for items,n in [(languages,6),(bands,2)]:
        assert all(len(r)==n+1 and r.keys()==items[0].keys() for r in items)
    save_csv('language_blind.csv',languages)
    save_csv('bands_blind.csv',bands)


if __name__=='__main__':
    main()
