"""Decode each reply against the output schema without looking at target labels."""
from pathlib import Path
from collections import defaultdict
import re
import sys
import unicodedata
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import ROOT,check,read,save,csvout,TAGS,VALID


def decode(raw):
    lines=defaultdict(list)
    rejected=[]
    for num,line in enumerate(raw.splitlines()):
        plain=''.join(c for c in line if unicodedata.category(c)!='Cf' and not c.isspace())
        if not plain:
            continue
        m=re.fullmatch(r'(\d\d)(.{8})',plain)
        if not m or not 1<=int(m[1])<=96:
            rejected.append(num+1)
        else:
            lines[m[1]].append(m[2])
    out=[]
    bad=[]
    for n in range(1,97):
        i=f'{n:02}'
        text=lines[i][0] if len(lines[i])==1 else '????????'
        valid=''.join(c if c in allowed else '?' for c,allowed in zip(text,('DMX',)*4+VALID,strict=True))
        if '?' in valid:
            bad.append(i)
        out.append(dict(id=i,transcript=valid[:4],answers=valid[4:]))
    return out,dict(rejected_lines=rejected,invalid_rows=bad,valid=96-len(bad),
                    invisible=sum(unicodedata.category(c)=='Cf' for c in raw))


def main():
    check('locked.sha256')
    check('replies.sha256')
    rows=[]
    diagnostics={}
    for tag in TAGS:
        values,diag=decode((ROOT/'responses'/(tag+'.txt')).read_text())
        diagnostics[tag]=diag
        rows.extend(dict(tag=tag,**v) for v in values)
        print(tag,diag)
    csvout('decoded.csv',rows)
    save('format.json',diagnostics)


if __name__=='__main__':
    main()
