"""Check when iNaturalist observations were created. Do not alter any predictions."""
import csv
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parent
DATES = ROOT.parent / 'beans_gap/four/source_dates.csv'
CUTOFF = '2025-04-01'


def read(name):
    with (ROOT/name).open() as f:
        return list(csv.DictReader(f))


def digest(s):
    return sha256(s.encode()).hexdigest()


def join_dates():
    assert sha256(DATES.read_bytes()).hexdigest() == '40fbaac63d206276b0588baf6280d5e571f2cd905920b9e2cbf1f8bc5b761fb5'
    with DATES.open() as f:
        lookup = {(digest('inat_'+q['observation']+'.wav'),digest('sound:'+q['sound'])):
                   q['verified_creation_date_utc'] for q in csv.DictReader(f)}
    with (ROOT/'creation.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['path','observation_created_utc'])
        for row in read('source_check.csv'):
            if row['panel'] != 'current':
                continue
            value = lookup[(row['observation_hashes'],row['sound_hashes'])]
            writer.writerow([row['path'],date.fromisoformat(value).isoformat()])


def main():
    if sys.argv[1:] == ['--official']:
        join_dates()
    sample = read('scored.csv')
    times = read('creation.csv')
    assert len(times) == 270 and [q['path'] for q in times] == [q['path'] for q in sample]
    recent = [date.fromisoformat(q['observation_created_utc']) >= date.fromisoformat(CUTOFF) for q in times]
    result = {}
    for label, use in [('since_april', recent), ('before_april', [not x for x in recent]),
                       ('since_april_absent_608', [x and r['absent_from_608']=='1' for x,r in zip(recent,sample)])]:
        panel = [r for r,keep in zip(sample,use) if keep]
        groups = [[r for r in panel if r['gold']==k] for k in '123']
        counts = list(map(len,groups))
        row = dict(n=len(panel), per_class=counts, species=len({r['species'] for r in panel}), methods={})
        print(label, len(panel), 'files', counts, row['species'], 'species')
        for method in read('blind.csv')[0]:
            if method == 'path':
                continue
            hits = [sum(q[method][0] == q['gold'] for q in group) for group in groups]
            score = mean(x/n for x,n in zip(hits,counts))
            row['methods'][method] = dict(correct=sum(hits), correct_by_class=hits, balanced_accuracy=score)
            print(f'  {method:<16}{sum(hits):3d}   {score:6.2%}', hits)
        result[label] = row
    (ROOT/'date_audit.json').write_text(json.dumps(result, indent=1)+'\n')


if __name__ == '__main__':
    main()
