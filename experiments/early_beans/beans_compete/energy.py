"""Apply the identical fixed rule to four representations. No fitted coefficients."""
from bisect import bisect_left, bisect_right
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import correlation, mean

ROOT = Path(__file__).resolve().parent


def ranks(data):
    s = sorted(data)
    return [(bisect_left(s,x) + bisect_right(s,x)+1)/2 for x in data]


def vote(word):
    v = [word[j] for j in [1,3,0]]
    return [int(d == max(v)) / v.count(max(v)) for d in v]


def main():
    for file in ('energy_plan.sha256','energy_data.sha256','results.sha256'):
        for line in (ROOT/file).read_text().splitlines():
            digest, path = line.split('  ',1)
            assert sha256((ROOT/path).read_bytes()).hexdigest() == digest
    measured = json.loads((ROOT/'energy_input.json').read_text())
    bank = [sorted(col) for col in zip(*(r['removed'] for r in measured['reference']))]
    evidence = json.loads((ROOT/'evidence.json').read_text())
    with (ROOT/'scored.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(evidence) == len(rows) == len(measured['test']) == 270
    assert len(bank) == 4 and all(len(col) == 128 for col in bank)
    digits = []
    for m,d,r in zip(measured['test'],evidence,rows):
        assert m['path'] == d['path'] == r['path'] and m['digest'] == d['digest']
        digits.append(''.join(str(min(9, bisect_right(col,x)*10//128)) for col,x in zip(bank,m['removed'])))
    out = dict(energy_deciles=digits, methods={})
    for name in ['energy','perch','song','mel']:
        words = digits if name=='energy' else [d[name][3:] for d in evidence]
        y = [int(r['gold'])-1 for r in rows]
        votes = [vote(w) for w in words]
        scores = {}
        for label,idx in [('all',range(len(rows))),('absent_608',[i for i,r in enumerate(rows) if r['absent_from_608']=='1'])]:
            recall = [mean(votes[i][a] for i in idx if y[i] == a) for a in range(3)]
            scores[label] = dict(n=len(idx), accuracy=mean(recall), recall=recall,
                                 ties=sum(max(votes[i]) < 1 for i in idx))
        if name != 'energy':
            scores['spearman'] = [correlation(ranks([v['removed'][b] for v in measured['test']]),
                                              ranks([v[name+'_delta'][3+b] for v in evidence])) for b in range(4)]
        out['methods'][name] = scores
        print(name,'accuracy',round(100*scores['all']['accuracy'],2),'recall',[round(100*v,1) for v in scores['all']['recall']],
              'different species',round(100*scores['absent_608']['accuracy'],2),'rho',[round(v,3) for v in scores.get('spearman',[])])
    (ROOT/'energy.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
