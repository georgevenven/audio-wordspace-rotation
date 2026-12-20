"""Greedy, output-length-capped Glimmer captions. Each question has its own sequence."""
from glimmer import *
STREAMS=10
WIDTH=1792
LIMIT=128
class Captioner(Glimmer):
    def __init__(self):
        self.context=WIDTH
        self.closed=False
        self.lib=lib=ct.CDLL(str(ROOT/'tools/caption.so'))
        ip=ct.POINTER(ct.c_int)
        lib.open_captions.argtypes=[ct.c_char_p,ct.c_int,ct.c_int]
        lib.greedy_many.argtypes=[ip,ip,ct.c_int,ct.c_int,ip]
        lib.tokenize.argtypes=[ct.c_char_p,ip,ct.c_int,ct.c_bool]
        lib.piece.argtypes=[ct.c_int,ct.c_char_p,ct.c_int]
        self.n=lib.open_captions(str(ROOT/'models'/MODEL).as_posix().encode(),WIDTH,STREAMS)
        assert self.n==202048
        self.tokens=self.calls=self.cached=0
        self.t0=time.monotonic()

    def batch(self,questions):
        inputs=[render(**q) for q in questions]
        seqs=[self.toks(s) for s in inputs]
        lengths=np.array([len(t) for t in seqs],dtype='i4')
        assert max(lengths)+LIMIT<=WIDTH,max(lengths)
        tokens=np.concatenate(seqs)
        result=np.full((len(seqs),LIMIT),-1,'i4')
        def ptr(x):return x.ctypes.data_as(ct.POINTER(ct.c_int))
        status=self.lib.greedy_many(ptr(tokens),ptr(lengths),len(seqs),LIMIT,ptr(result))
        assert status==0,status
        answers=[]
        for i,ids in enumerate(result):
            ids=ids[ids>=0]
            msg=b''.join(self.piece(t) for t in ids).decode(errors='replace').strip()
            answers.append(dict(input_sha=H(inputs[i]),tokens=len(seqs[i]),generated=len(ids),text=msg,token_ids=ids.tolist()))
            self.calls+=1
            self.tokens+=len(seqs[i])+len(ids)
        return answers

def smoke(g):
    words=['ORANGE','OWLS','WHITE','MOSS','TEAL','PETREL','MIST','SONG','FROG','RIVER']
    checks=[dict(prompt=f'Output just this single word in capitals with no punctuation. {q}',system='Copy the requested word.') for q in words]
    def probe(q):
        obs=g.batch(q)
        print([v['text'] for v in obs],flush=True)
        return [v['text'] for v in obs]
    assert probe(checks)==words
    assert probe(checks[::-1])==words[::-1]
    assert probe(checks[-3:-2])==words[-3:-2]
    print('short isolated, forward and reverse batches verified',flush=True)

def freeze_captions(where,jobs,files):
    where.mkdir(exist_ok=True,parents=True)
    for x in jobs.values():render(**x)
    f=where/'jobs.json'
    if f.exists():assert jobs==jread(f)
    else:save(f,jobs,True)
    deps=['bridge/narrator.py','bridge/glimmer.py','tools/caption.cpp','tools/read.cpp','common.py','docs/design.md',
        'sources/chat_template.jinja','sources/model.json','sources/llama_sha.txt']
    freeze(where/'inputs.sha256',[f,*[ROOT/p for p in deps+files]])
    print(where,'captions',len(jobs),hashfile(f)[:12])
def records(where):
    check(where/'inputs.sha256')
    jobs=jread(where/'jobs.json')
    old={}
    file=where/'answers.jsonl'
    if file.exists():
        for line in file.read_text().splitlines():
            row=json.loads(line)
            key=row['key']
            assert key not in old and row['input_sha']==H(render(**jobs[key]))
            assert row['generated']==len(row['token_ids'])<=LIMIT
            old[key]=row
    return jobs,old
def complete(where):
    check(where/'answers.sha256')
    jobs,old=records(where)
    assert old.keys()==jobs.keys()
    return old
def run(g,where):
    jobs,old=records(where)
    todo=[k for k in jobs if k not in old]
    print('pending',where,len(todo))
    path=where/'answers.jsonl'
    with path.open('a',buffering=1) as out:
        for j in range(0,len(todo),STREAMS):
            block=todo[j:j+STREAMS]
            replies=g.batch([jobs[k] for k in block])
            for key,ans in zip(block,replies):
                print(json.dumps(dict(key=key,**ans),ensure_ascii=False,separators=(',',':')),file=out)
            if j%100==0 or j+STREAMS>=len(todo):print('captions',j+len(block),'/',len(todo),g.report(),flush=True)
    assert records(where)[1].keys()==jobs.keys()
    freeze(where/'answers.sha256',[where/'inputs.sha256',path])
if __name__=='__main__':
    with Captioner() as g:
        smoke(g)
        for folder in sys.argv[1:]:run(g,Path(folder).resolve())
