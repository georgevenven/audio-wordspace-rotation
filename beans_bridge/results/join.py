"""Build one prediction ledger and verify item keys, input files and normalized targets before regrading."""
from common import *
from metrics import reference,parse_choice_set,letters
from comparison import R,COLUMNS,collect,EPISODES,SPLIT
import regrade
import gzip,io,sys,csv,functools
from beans_next.metrics.regression import extract_numeric_value

def source_path(t,kind):
    if kind in ['scenes','meaning']:return ROOT/kind/'reports'/(t+'.csv')
    if kind=='catalog':return ROOT/'catalog/taxonomy-scored.csv'
    if kind=='snr':return ROOT/'instruments/snr_scored.csv'
    if kind=='transfer':return ROOT/'transfer'/SPLIT[t]/'scored.csv'
    return ROOT/kind/'scored.csv'
@functools.lru_cache(maxsize=45)
def records(path):
    with path.open(newline='',encoding='utf-8') as f:
        items=list(csv.DictReader(f))
    table={(r.get('task',''),r['id']):r for r in items}
    assert len(table)==len(items)
    return table
def targets(t,items,raw):
    if t in EPISODES:
        use_set=EPISODES[t] in ['dcase','gibbon']
        result=[]
        for v in raw:
            found=parse_choice_set(v,multiple=use_set)
            assert found is not None
            result.append(''.join(sorted(found)).upper() or '-')
        return result
    if t in ['zebra-description','crow-description','t2-behavior'] or t.endswith('-mcq'):
        return letters(items,raw)
    if t.startswith('f0-mean') or t=='t1-snr-regression':
        return [extract_numeric_value(x,unit='Hz' if t.startswith('f0-mean') else 'dB') for x in raw]
    return raw
def establish(t,detail,src,task,key,gold,audio):
    family,method=detail['method'].split('.')
    query_task=EPISODES[t] if family in ['tier4','sequence'] else task
    match=src.get((query_task,key),src.get(('',key)))
    assert match is not None,(t,key,family)
    assert match.get('audio',match.get('query'))==audio,(t,key,match.get('audio'),audio)
    if t.startswith('f0-mean') or t=='t1-snr-regression':
        assert abs(float(match['gold'])-float(gold))<1.e-9
    elif regrade.flag(match['gold'])!=regrade.flag(gold):
        raise ValueError((t,key,match['gold'],gold))
    a=match[method]
    if t in LABELS:return {'0':'No','1':'Yes'}[a]
    return a
def task_rows(entry,dependencies):
    t=entry['task']
    data=jread(D/(t+'.json'))
    truth=targets(t,data,reference(data))
    sources={}
    for c in COLUMNS:
        if not entry[c]:continue
        file=source_path(t,entry[c]['method'].split('.')[0])
        dependencies.add(file);sources[c]=records(file)
    out=[]
    for row,y in zip(data,truth,strict=True):
        k=row['id']
        a=Path(row['paths'][-1]).stem
        joined=dict(task=t,id=k,recording=a,gold=str(y))
        for c in COLUMNS:
            if entry[c]:joined[c]=establish(t,entry[c],sources[c],row['task'],k,y,a)
        out.append(joined)
    return out
def main(draft):
    if not draft:check(R/'comparison.sha256')
    info=collect(True) if draft else jread(R/'comparison.json')
    data=[];dependencies=set();checks=0;nt=0
    for q in info['rows']:
        if not any(q[c] for c in COLUMNS):continue
        items=task_rows(q,dependencies)
        checks+=regrade.audit_entry(q,items)
        data.extend(items)
        nt+=1
        print(q['task'],len(items),'verified',flush=True)
    print('rows',len(data),'tasks',nt,'task-method scores',checks,flush=True)
    if draft:return
    assert nt==45 and len(data)==37718
    raw=io.StringIO(newline='')
    writer=csv.DictWriter(raw,fieldnames=list(data[0]))
    writer.writeheader();writer.writerows(data)
    dest=R/'predictions.csv.gz'
    code=gzip.compress(raw.getvalue().encode('utf-8'),compresslevel=8,mtime=0)
    if dest.exists():assert dest.read_bytes()==code
    else:dest.write_bytes(code)
    assert regrade.main()==checks
    freeze(R/'predictions.sha256',[R/'comparison.sha256',R/'environment.sha256',dest,*dependencies,
          Path(__file__),R/'regrade.py',ROOT/'metrics.py'])
if __name__=='__main__':main('--draft' in sys.argv)
