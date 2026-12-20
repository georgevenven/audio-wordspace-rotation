"""Alternate elicitation of clock rates, durations and carrier frequencies in ordinary language."""
from facts import *
from caption_run import Captioner,records,complete,run,smoke
import re
import sys

OPEN=A/'free-facts'


def stimuli():
    prompts={}
    for axis,cases in queries().items():
        name,units=WHICH[axis][:2]
        for tag,item in cases:
            words=[
                f'What is the {name} of {item}, in {units}? Give a typical measured value from acoustics research.',
                f'Estimate the {name} of {item}. Give one number in {units} without any other text.',
                f'For {item}, about how many {units} is the {name}? If the literature reports a range, choose its midpoint.']
            for j,question in enumerate(words):
                prompts[f'{tag}/{axis}/{j}']=dict(prompt=question,
                    system='You are a bioacoustics researcher. Respond with a single approximate numeric value in the requested unit. Do not give a range or explanation.')
    return prompts


def parse(text,axis):
    clean=re.sub(r'(?<=\d),(?=\d{3}(?:\D|$))','',text.strip().lower())
    found=re.search(r'(?<!\w)(?:\d+\.?\d*|\.\d+)',clean)
    if not found:return None
    number=float(found[0])
    tail=clean[found.end():].lstrip(' *-')
    if axis in ('wing','carrier') and tail.startswith(('khz','kilohertz')):number*=1000
    if axis=='duration' and re.match(r'(?:s|seconds?|sec)\b',tail):number*=1000
    return number if 0<number<2.e6 else None


def prepare():
    assert parse('1,400 Hz','carrier')==1400
    assert parse('1.4 kHz','carrier')==1400
    assert parse('2.6 seconds','duration')==2600
    assert parse('2600 ms','duration')==2600
    assert parse('unknown','pulse') is None
    check(A/'estimates.sha256')
    data=stimuli();assert len(data)==90
    OPEN.mkdir(exist_ok=True,parents=True)
    save(OPEN/'jobs.json',data,True)
    freeze(OPEN/'inputs.sha256',[OPEN/'jobs.json',Path(__file__),ROOT/'docs/free-facts.md',A/'estimates.sha256',
            ROOT/'results/caption-loader.sha256',ROOT/'tools/caption.cpp',ROOT/'bridge/caption_run.py'])
    lengths=[len(v['prompt']) for v in data.values()]
    print(len(data),'open prompts',max(lengths),'characters')


def score():
    replies=complete(OPEN)
    original=jread(A/'estimates.json')
    output={}
    for axis,cases in queries().items():
        for tag,what in cases:
            texts=[replies[f'{tag}/{axis}/{j}']['text'] for j in range(3)]
            raw=[parse(t,axis) for t in texts]
            valid=[v for v in raw if v is not None]
            estimate=float(np.median(valid)) if valid else original[tag][axis]['mode']
            print(tag,axis,'values',raw,'estimate',estimate)
            output.setdefault(tag,{})[axis]=dict(estimate=estimate,answers=texts,parsed=raw,n=len(valid))
    save(A/'free-estimates.json',output)
    freeze(A/'free-estimates.sha256',[A/'free-estimates.json',OPEN/'answers.sha256',Path(__file__)])


if __name__=='__main__':
    if 'prepare' in sys.argv:prepare()
    else:
        with Captioner() as g:
            smoke(g)
            run(g,OPEN)
        score()
