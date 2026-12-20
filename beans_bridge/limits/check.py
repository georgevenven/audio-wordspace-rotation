"""Check a deterministic bound on fixed response preferences, with Python alone."""
import csv
from fractions import Fraction
from hashlib import sha256
import itertools
import json
from pathlib import Path

F = Path(__file__).resolve().parent
ROOT = F.parent
TARGETS = ('nearest','truth')
BANKS = ('pooled','timbre')


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def examples(bank):
    with (ROOT/'proof/questions.csv').open() as f:
        files = {r['item']:r for r in csv.DictReader(f)}
    with (ROOT/'question/paired.csv').open() as f:
        scores = {r['id']:r for r in csv.DictReader(f) if r['encoder']==bank and r['domain']!='zebra'}
    log = {}
    with (ROOT/'question/outputs.jsonl').open() as f:
        for x in map(json.loads,f):
            task,k,encoder,t = x['key']
            if encoder!=bank or k not in scores or t not in ('rigid','random'):
                continue
            require(task==scores[k]['domain'] and (k,t) not in log,'Duplicate or wrong group')
            log[k,t] = x
    out = {}
    for k in sorted(scores):
        s = scores[k]
        h = files[k]
        require(int(s['truth'])=='ABCD'.index(h['truth']) and h['group']==s['domain'],'Mismatched labels')
        sounds = set(h[a] for a in 'ABCDQ')
        require(int(s['duplicate'])==int(len(sounds)<5),'Unexpected internal duplication')
        if len(sounds)<5:
            continue
        r,w = log[k,'random'],log[k,'rigid']
        for name in ('order','prompt','choices','style','tokens'):
            require(r[name]==w[name],'A comparison changed the prompt')
        require(sorted(r['order'])==list('ABCD') and r['style']=='knn','Bad label list')
        for label,x in [('random',r),('rigid',w)]:
            valid = x['top'] in x['choices']
            p = x['choices'].index(x['top']) if valid else -1
            require(p==int(s[label])==x['prediction'],'Wrong first token')
            if valid:
                require(x['order'][p]==x['piece'] and x['logits'][p]==max(x['logits']),'Bad token mapping')
                require(x['stopped']==(x['next_token'] in (200001,200008)),'Inconsistent stop')
            complete = p if valid and x['stopped'] else -1
            require(complete==int(s[label+'_complete']),'Wrong completed reply')
        out[k] = dict(truth=int(s['truth']),nearest=int(s['nearest']),files=sounds,
                     condition=(s['domain'],r['order'],r['prompt'],tuple(r['choices'])),
                     z=tuple(map(Fraction.from_float,r['logits'])),word=int(s['rigid_complete']),
                     random=int(s['random_complete']))
    require(len(scores)==600 and len(out)==598,'Unexpected trial count')
    return out


def tension(s,t,target):
    """Positive means the exchanged sum exceeds the intended one."""
    a,b = s[target],t[target]
    return (s['z'][b]-s['z'][a]) + (t['z'][a]-t['z'][b])


def report(rows,pairs,target):
    used = set()
    gaps = []
    for left,right in pairs:
        require(left!=right and left not in used and right not in used,'Reused trial')
        s,t = rows[left],rows[right]
        require(s[target]!=t[target] and s['condition']==t['condition'],'Wrong pair')
        require(s['files'].isdisjoint(t['files']),'Shared file in pair')
        diff = tension(s,t,target)
        require(diff>0,'Conflict has nonpositive margin')
        gaps.append(diff)
        used.update([left,right])
    bound = len(rows)-len(pairs)
    actual = sum(r['word']==r[target] for r in rows.values())
    initial = sum(r['random']==r[target] for r in rows.values())
    require(initial<=bound,'Observed random-frame output contradicts bound')
    return dict(n=len(rows),random=initial,word=actual,conflicts=len(pairs),
                minimum_margin=float(min(gaps)),ceiling=bound,excess=actual-bound)


def verify():
    hashes = ROOT/'SHA256SUMS.txt'
    if hashes.exists():
        for line in hashes.read_text().splitlines():
            h,p = line.split('  ',1)
            f = (ROOT/p).resolve()
            require(f.is_relative_to(ROOT) and sha256(f.read_bytes()).hexdigest()==h,'Changed file '+p)
    pairings = json.loads((F/'pairs.json').read_text())
    expected = json.loads((F/'bounds.json').read_text())
    for bank in BANKS:
        items = examples(bank)
        for target in TARGETS:
            d = report(items,pairings[bank][target],target)
            require(d==expected[bank][target],'Inconsistent published number')
            print(bank,target,'certified mistakes',d['conflicts'],'ceiling',d['ceiling'],
                  'observed in word frame',d['word'],'of',d['n'])


if __name__=='__main__':
    verify()
