"""Shared job format and fault-tolerant execution for local, independent prompts."""
from glimmer import *
def task(prompt,symbols='ABCD',system=None,prefix=''):
    return dict(prompt=prompt,letters=list(symbols),system=system,prefix=prefix)
def freeze_jobs(where,jobs,sources):
    where=Path(where);where.mkdir(exist_ok=True,parents=True)
    p=where/'jobs.json';man=where/'inputs.sha256'
    if p.exists():assert jread(p)==jobs,'inputs changed after lock'
    else:save(p,jobs,True)
    deps=['common.py','bridge/choices.py','bridge/glimmer.py','tools/read.cpp','sources/llama_sha.txt','sources/model.json','sources/chat_template.jinja','docs/design.md']
    freeze(man,[p]+[ROOT/x for x in deps+sources])
    print(where.name,'locked',len(jobs),'inputs',hashfile(p)[:12])
def run(where,g,chunk=100):
    where=Path(where);check(where/'inputs.sha256')
    jobs=jread(where/'jobs.json')
    dest=where/'answers.jsonl'
    records={}
    if dest.exists():
        for line in dest.read_text().splitlines():
            r=json.loads(line)
            assert r['key'] not in records and r['key'] in jobs
            j=jobs[r['key']];assert H(render(j['prompt'],j['system'],j['prefix']))==r['input_sha']
            records[r['key']]=r
    todo=[k for k in jobs if k not in records]
    print(where.name,'pending',len(todo),flush=True)
    with dest.open('a',buffering=1) as out:
        for i,k in enumerate(todo):
            q=jobs[k];record=g.score(**q)
            record['key']=k
            print(json.dumps(record,ensure_ascii=False,separators=(',',':'),allow_nan=False),file=out)
            records[k]=record
            if not (i+1)%chunk or i+1==len(todo) or i==0:print(where.name,i+1,'/',len(todo),g.report(),flush=True)
    freeze(where/'answers.sha256',[where/'inputs.sha256',dest])
    return records
def answers(where):
    where=Path(where);check(where/'inputs.sha256');check(where/'answers.sha256')
    jobs=jread(where/'jobs.json')
    records={r['key']:r for r in map(json.loads,(where/'answers.jsonl').read_text().splitlines())}
    assert jobs.keys()==records.keys()
    for k,r in records.items():
        q=jobs[k]
        assert H(render(q['prompt'],q['system'],q['prefix']))==r['input_sha']
        assert r['symbols']==q['letters'] and len(r['logits'])==len(r['symbols'])
        assert q['letters'][int(np.argmax(r['logits']))]==r['top']
    return records
if __name__=='__main__':
    with Glimmer() as g:
        for folder in sys.argv[1:]:run(Path(folder),g)
