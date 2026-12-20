"""Save outputs of exact matched Glimmer prompts. Read no geometry decisions."""
from method import *
from carrier import Reader,CODES
import json


def records():
    dest=F/'answers.jsonl'
    answers={}
    if dest.exists():
        for entry in map(json.loads,dest.read_text().splitlines()):
            key=tuple(entry['key'])
            assert key not in answers
            assert entry['top']==CODES[np.argmax(entry['logits'])]
            answers[key]=entry
    return answers


def run():
    check(F/'audio.sha256')
    check(F/'transform.sha256')
    freeze(F/'inputs.sha256',[F/'transform.sha256',F/'read.py',F/'grade.py',
                             ROOT/'bridge/glimmer.py',ROOT/'bridge/vectors.py',ROOT/'metrics.py'])
    pending=records()
    from_checkpoint=len(pending)
    dest=F/'answers.jsonl'
    n=0
    with Reader() as model, dest.open('a',buffering=1) as out:
        start,where,letters,text_sha=model.blank('copy',1)
        with np.load(F/'vocab.npz') as g:
            assert np.array_equal(model.embed(g['ids']),g['words'])
            assert model.natural==g['norm']
        h=start.copy()
        for key,vectors in batches():
            n+=1
            h[where]=vectors
            digest=H(h.tobytes())
            if key in pending:
                assert digest==pending.pop(key)['input_sha']
                continue
            score=model.forward(h)[letters].astype(float)
            row=dict(key=key,top=CODES[int(score.argmax())],logits=score.tolist(),input_sha=digest,
                     vectors_sha=H(vectors.tobytes()),text_sha=text_sha)
            print(json.dumps(row,separators=(',',':'),allow_nan=False),file=out)
            if n%500==0:
                print(n,'/',total(),model.report())
        assert not pending and model.calls+from_checkpoint==n==total()
    assert len(records())==total()
    freeze(F/'answers.sha256',[dest,F/'inputs.sha256'])
    print('Frozen',n,'trials, prompt',text_sha)


if __name__=='__main__':
    run()
