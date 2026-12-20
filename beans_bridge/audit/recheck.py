"""Independently check recorded source IDs, original note hashes and meanings, with only the Python stdlib."""
from pathlib import Path
from collections import Counter,defaultdict
import argparse,csv,hashlib,json,re,unicodedata,urllib.parse,urllib.request

FOLDER=Path(__file__).resolve().parent
API='https://api.gbif.org/v1'
BIRD='b1047888-ae52-4179-9dd5-5448ea342a24'
BAT='6bd8ad26-218d-4657-8549-c30d69356664'
VALUE=r'([+-]?\s*\d+(?:[.,]\d+)?)'
NUM=VALUE+r'\s*d\s*b(?:fs)?\b'
SNR=re.compile(rf'\bSNR(?:\]\([^)]+\))?\s*:?\s*{NUM}',re.I)
NORM=r'\bnormali[sz](?:e|ed|ing|ation)\b'
GAP=r'[\s:;,.()]*'
LEVEL=re.compile(rf'(?:{NUM}{GAP}{NORM}|{NORM}{GAP}(?:(?:peak|to|at|level|of){GAP}){{0,4}}{NUM})',re.I)
RATIO=re.compile(r'\b(?:w?\s*s\s*[./]?\s*n\s*[./]?\s*r|signal[\s\-]*to[\s\-]*noise|s\s*/\s*n|signal[\s/]*noise)\b',re.I)
TYPES=('explicit_snr','normalization_minus3','normalization_other','other_db')


def number(s):
    return float(re.sub(r'\s+','',s).replace(',','.'))


def determine(note,target):
    s=unicodedata.normalize('NFKC',note).replace('−','-').replace('–','-')
    readings=set(number(k) for k in SNR.findall(s))
    levels=set(number(a or b) for a,b in LEVEL.findall(s))
    if target in readings:return 'explicit_snr'
    if RATIO.search(s):raise ValueError('An SNR is mentioned but its value does not match the recorded target.')
    if target in levels:
        return 'normalization_minus3' if target==-3. else 'normalization_other'
    if not re.search(r'\bdb\b|\dd[bB]',s,re.I):raise ValueError('No decibel reference in archived note')
    return 'other_db'


def validate(rows):
    if len(rows)!=398 or any(len({r[k] for r in rows})!=398 for k in ['xc','gbif_id','audio']):
        raise ValueError('Expected 398 distinct public recordings')
    counts=Counter()
    for r in rows:
        code=r['xc']
        if not re.fullmatch(r'XC\d+',code) or r['source']!='https://xeno-canto.org/'+code[2:]:
            raise ValueError('Unexpected public catalogue number')
        if r['dataset'] not in [BIRD,BAT] or r['gbif']!=API+'/occurrence/'+r['gbif_id']:
            raise ValueError('Unexpected GBIF source')
        if r['meaning'] not in TYPES or not re.fullmatch('[0-9a-f]{64}',r['note_sha256']):
            raise ValueError('Unexpected note category or digest')
        if r['regression_id']:
            counts[r['meaning']]+=1
            if (r['meaning']=='normalization_minus3')!=(float(r['target_db'])==-3):
                raise ValueError('Incorrect flag for '+code)
    if counts!=Counter(explicit_snr=288,normalization_minus3=98,normalization_other=6,other_db=5):
        raise ValueError(counts)
    return counts


def get_notes(rows):
    """Use catalogue numbers only. No benchmark answers, files or model data are included in requests."""
    groups=defaultdict(dict)
    for r in rows:groups[r['dataset']][r['xc']]=r
    for ds,subset in groups.items():
        allcodes=sorted(subset)
        for start in range(0,len(allcodes),28):
            ids=allcodes[start:start+28]
            args=urllib.parse.urlencode(dict(datasetKey=ds,catalogNumber=ids,limit=100),doseq=True)
            req=urllib.request.Request(API+'/occurrence/search?'+args,
                    headers={'User-Agent':'Bioacoustic metadata check/1.0 (public recording catalogue numbers)'})
            with urllib.request.urlopen(req,timeout=40) as resp:reply=json.load(resp)
            if not reply['endOfRecords']:raise ValueError('Unexpected pagination')
            seen=set()
            for v in reply['results']:
                code=v['catalogNumber']
                if v['datasetKey']!=ds or code not in ids or code in seen or not v['occurrenceID'].endswith('/'+code):
                    raise ValueError('Unexpected response '+code)
                if str(v['key'])!=subset[code]['gbif_id']:raise ValueError('GBIF key changed for '+code)
                seen.add(code)
                yield subset[code],v.get('fieldNotes') or ''
            if seen!=set(ids):raise ValueError('Not found '+str(set(ids)-seen))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh',action='store_true',help='Retrieve public field notes from GBIF and verify all 398 rows.')
    args=parser.parse_args()
    with (FOLDER/'source_review.csv').open(newline='',encoding='utf8') as f:rows=list(csv.DictReader(f))
    print('Archived source links and label counts',dict(validate(rows)))
    if args.refresh:
        verified=0
        for record,note in get_notes(rows):
            if hashlib.sha256(note.encode()).hexdigest()!=record['note_sha256']:
                raise ValueError('The public text changed for '+record['xc']+'. Check the GBIF history.')
            label=float(record['target_db']) if record['regression_id'] else None
            if determine(note,label)!=record['meaning']:raise ValueError('Unexpected interpretation of '+record['xc'])
            verified+=1
        print('Exact catalogue IDs, field note SHA-256 and interpretation verified',verified)
    else:print('No network requests. Use --refresh to check the actual public notes.')


if __name__=='__main__':main()

