"""Controlled replication of the original SongMAE + spectrogram method."""
from display import *
from eye import Vision,render_image
import sys
SYS="""Match one of the four expert descriptions to the foreground vocalization in a 3-second recording of a crow. Use any acoustic evidence displayed. Both plots run left to right in seconds. The upper panel is a spectrogram, where brighter means louder. The lower panel compares instants with one another. A bright block can indicate a sustained sound. Off-diagonal patches can show repetitions. Empty panels convey no information. Focus on the main call, its duration, pitch, shape, harmonic structure and changes in intensity. Quiet background sounds may be unrelated. Reply with one letter."""
def question(row):
    return row['question'].replace('<Audio><AudioHere></Audio>','').strip()
def prepare():
    jobs={}
    for r,panels in items():
        jobs[r['id']]={'prompt':question(r),'images':{m:H(x.tobytes()) for m,x in panels.items()}}
    assert len(jobs)==200
    if (V/'jobs.json').exists():assert jread(V/'jobs.json')==jobs
    else:save(V/'jobs.json',jobs,True)
    files=['common.py','docs/vision.md','vision/eye.py','vision/display.py','vision/jobs.json','vision/experiment.py','vision/matrix.py','bridge/glimmer.py','tools/read.cpp','tools/vision.cpp','sources/chat_template.jinja','sources/model.json','sources/llama_sha.txt','data/crow-description.json']
    freeze(V/'inputs.sha256',[ROOT/f for f in files])
    print('Six images per question. All pixels hashed for',len(jobs),'recordings.')
def read_answers():
    check(V/'inputs.sha256')
    jobs=jread(V/'jobs.json')
    found={}
    path=V/'answers.jsonl'
    if not path.exists():return found
    for line in path.read_text().splitlines():
        r=json.loads(line)
        k=(r['id'],r['mode'])
        job=jobs[k[0]]
        assert k not in found
        assert r['image_sha']==job['images'][k[1]]
        assert r['input_sha']==H(render_image(job['prompt'],SYS))
        assert r['top']=='ABCD'[np.argmax(r['logits'])]
        found[k]=r
    return found
def run():
    old=read_answers()
    jobs=jread(V/'jobs.json')
    with Vision() as g,(V/'answers.jsonl').open('a',buffering=1) as out:
        for i,(r,pics) in enumerate(items(),1):
            key=r['id']
            for mode,x in pics.items():
                if (key,mode) in old:continue
                v=g.score_image(x,question(r),system=SYS)
                assert v['image_sha']==jobs[key]['images'][mode]
                print(json.dumps(dict(id=key,mode=mode,**v),allow_nan=False,separators=(',',':')),file=out)
            if i==1 or i%10==0:print(i,'of 200 items',g.report(),flush=True)
    assert len(read_answers())==1200
    freeze(V/'answers.sha256',[V/'inputs.sha256',V/'answers.jsonl'])
if __name__=='__main__':
    {'prepare':prepare,'run':run}[sys.argv[1]]()
