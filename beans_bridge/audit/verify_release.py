"""Verify all 1,004 released questions against the audit ledger. Uses pyarrow and the standard library."""
from pathlib import Path
import argparse,csv,hashlib,io,json,re,sys,urllib.request
import pyarrow.parquet as pq
sys.path.insert(0,str(Path(__file__).resolve().parent))
from recheck import validate, FOLDER, TYPES

REVISION='bef51eaa9cba023266505ccbd276f87e19c7fef1'
EXPECTED='1ae8b0a890b71a0dcc8cb4b96806315aeaa50f5a9c04082ecdf21cfc53c1776f'
URL=f'https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Next/resolve/{REVISION}/test/metadata.parquet'
REG='t1-snr-regression'
CAT='t1-snr-mcq'


def read_csv(name):
    with (FOLDER/name).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def ensure(ok,msg):
    if not ok:raise ValueError(msg)


def release(p):
    if p:
        data=p.read_bytes()
    else:
        with urllib.request.urlopen(URL,timeout=60) as r:data=r.read()
    ensure(hashlib.sha256(data).hexdigest()==EXPECTED,'BEANS-Next release hash mismatch')
    cols=['task','id','messages','source_audio_ids','audio_paths','source_urls','source_datasets']
    table=pq.read_table(io.BytesIO(data),columns=cols,filters=[('task','in',[REG,CAT])])
    return table.to_pylist()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata',type=Path,help='Use a local metadata.parquet. Omit to fetch the pinned public file.')
    args=parser.parse_args()
    public=release(args.metadata)
    ledger=read_csv('task_rows.csv')
    source=read_csv('source_review.csv')
    validate(source)
    questions={q['id']:q for q in ledger}
    codes={r['xc']:r for r in source}
    ensure(len(public)==len(questions)==len(ledger)==1004,'Question count mismatch')
    ensure({r['id'] for r in public}==set(questions),'Question identifiers differ')
    for item in public:
        q=questions[item['id']]
        code,=item['source_audio_ids']
        rec=codes[code]
        name,=item['audio_paths']
        ensure(item['task']==q['task'] and code==q['xc'] and rec['meaning']==q['meaning'],q['id'])
        ensure(rec['audio']==q['audio']==Path(name).stem,q['id'])
        ensure([rec['source']]==item['source_urls'] and item['source_datasets']==['xeno-canto'],q['id'])
        answer=item['messages'][-1]
        ensure(answer['role']=='assistant',q['id'])
        if q['task']==REG:
            ensure(q['id']==rec['regression_id'],q['id'])
            raw=re.fullmatch(r'([+-]?\d+(?:\.\d+)?)\s*dB',answer['content'])
            ensure(raw and float(raw[1])==float(q['reference'])==float(rec['target_db']),q['id'])
        else:
            ensure(q['id'] in rec['mcq_ids'].split() and q['reference']==answer['content'].upper(),q['id'])
    print('Exact BEANS-Next public ID, task, audio, target and original source matches',len(public))
    summary=json.loads((FOLDER/'summary.json').read_text())
    groups={'all':TYPES,'excl_minus3':TYPES[:1]+TYPES[2:],'all_normalization':TYPES[1:3],
            'no_explicit_snr':TYPES[1:],**{m:[m] for m in TYPES}}
    for g,include in groups.items():
        for label,task in [('mcq',CAT),('regression',REG)]:
            check=summary[g][label]
            rows=[q for q in ledger if q['meaning'] in include and q['task']==task]
            ensure(len(rows)==check['n'],(g,label))
            for key in ['weighted','unweighted','inverse_broadband']+(['lm_meter'] if task==CAT else []):
                def cost(q):
                    if task==CAT:return int(q['reference']==q[key])
                    return abs(float(q['reference'])-float(q[key]))
                measured=sum(cost(x) for x in rows)/len(rows)
                ensure(abs(measured-check['comparisons'][key]['score'])<1.e-10,(g,label,key))
    print('Recomputed headline and subgroup errors from the recorded predictions.')


if __name__=='__main__':main()

