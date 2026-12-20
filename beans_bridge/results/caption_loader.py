"""Link immutable caption inputs to the one-line runtime path correction."""
from common import *
from caption_run import complete,WIDTH,LIMIT
from glimmer import MODEL

before=ROOT/'bridge/narrator.py'
after=ROOT/'bridge/caption_run.py'
old=b"str(ROOT/'models'/MODEL).as_posix().encode()"
new=b"str(ROOT/'models'/MODEL).encode()"
assert before.read_bytes().count(old)==1
assert before.read_bytes().replace(old,new)==after.read_bytes()
paths=['scenes/structure/captions','meaning/t1-caption','meaning/t2-captioning']
evidence=[before,after,Path(__file__),ROOT/'captions1.sh',ROOT/'calls2.sh',ROOT/'docs/caption-loader.md']
freeze(ROOT/'results/caption-loader.sha256',evidence+[ROOT/p/'inputs.sha256' for p in paths])
sets={}
for folder in paths:
    d=ROOT/folder
    if not (d/'answers.sha256').exists():
        print('pending',folder)
        continue
    rows=complete(d)
    sets[folder]=dict(n=len(rows),at_limit=sum(r['generated']==LIMIT for r in rows.values()),
        empty=sum(not r['text'] for r in rows.values()))
    print(folder,sets[folder])
if len(sets)==len(paths):
    out=ROOT/'results/caption-loader.json'
    save(out,dict(sets=sets,model=MODEL,context=WIDTH,max_new_tokens=LIMIT))
    freeze(ROOT/'results/caption-run.sha256',[ROOT/'results/caption-loader.sha256',out]+[ROOT/p/'answers.sha256' for p in paths])
