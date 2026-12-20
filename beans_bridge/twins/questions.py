"""Match on a pre-existing acoustic estimate and then construct controls on fixed texts."""
from common import *
import re,sys
from choices import task,answers,freeze_jobs
from glimmer import render
from crow.questions import job,SYSTEM
HOME=ROOT/'twins'
NAMES=['neural','swap','timing','reverse','duration','text','mel']
TWO=['neural','detail','timing','duration','mel','decoder']
ORIGINAL=['neural','duration','text','mel']
LETTERS='ABCD'
Q2='Which acoustic description best matches this sound?\nOptions:\n'


def observations(source):
    return jread(C/('evidence_'+source+'.json'))


def pair():
    check(C/'locked.sha256')
    items=jread(D/'crow-description.json')
    assert len({r['paths'][0] for r in items})==len(items)==200
    estimate={k:v['feature']['duration'] for k,v in observations('neural').items()}
    ordered=sorted(estimate,key=lambda k:(estimate[k],rank('twins',k)))
    assert set(ordered)=={r['id'] for r in items}
    pairs=[]
    for i in range(0,len(ordered),2):
        a,b=sorted(ordered[i:i+2],key=lambda k:rank('twins-order',k))
        pairs.append(dict(ids=[a,b],duration=[estimate[a],estimate[b]],gap=abs(estimate[a]-estimate[b])))
    save(HOME/'pairs.json',pairs)
    freeze(HOME/'pairs.sha256',[HOME/'pairs.json',ROOT/'docs/twins.md',C/'locked.sha256',C/'evidence_neural.json',
           D/'crow-description.json',Path(__file__)])
    print(len(pairs),'distinct pairs,',sum(r['gap']<=25 for r in pairs),'with <=25 ms gaps')


def rotate(question,n):
    parts=re.split(r'(?m)^([A-D])\) ',question)
    assert ''.join(parts[1::2])==LETTERS
    alternatives=[p.rstrip() for p in parts[2::2]]
    order=alternatives[-n:]+alternatives[:-n]
    text=parts[0]+'\n'.join(f'{code}) {v}' for code,v in zip(LETTERS,order,strict=True))
    if n==0:assert text==question.rstrip()
    return text


def invert(text):
    v=text.splitlines()
    for i in (4,5,6):
        title,numbers=v[i].split(' | ')
        v[i]=title+' | '+' '.join(numbers.split()[::-1])
    return '\n'.join(v)


def evidence():
    neural=observations('neural');mel=observations('mel');decoder=observations('decoder')
    for k in [*ORIGINAL,'decoder']:check(C/'runs'/k/'inputs.sha256')
    for sid,record in enumerate(jread(HOME/'pairs.json')):
        for j,k in enumerate(record['ids']):
            a=neural[k]['text'];v=a.splitlines()
            donor=neural[record['ids'][1-j]]['text'].splitlines()
            assert len(v)==len(donor)==8 and invert(invert(a))==a
            timing=v[0];duration=mel[k]['feature']['duration']
            swapped='\n'.join([timing,*donor[1:]])
            out=dict(neural=a,swap=swapped,timing=timing,reverse=invert(a),detail='\n'.join(v[1:]),
                duration=f'Estimated duration of one main call is {duration} milliseconds.',
                text='',mel=mel[k]['text'],decoder=decoder[k]['text'])
            yield sid,j,k,out


def four():
    check(HOME/'pairs.sha256')
    rows={r['id']:r for r in jread(D/'crow-description.json')}
    old={k:answers(C/'runs'/k) for k in ORIGINAL}
    jobs={};replay={}
    for _,_,k,features in evidence():
        for n in range(4):
            q=rotate(rows[k]['question'],n)
            for method in NAMES:
                request=job(q,features[method])
                key=k+'|'+method+'|'+str(n)
                if n==0 and method in ORIGINAL:
                    a=old[method][k]
                    assert H(render(request['prompt'],request['system'],request['prefix']))==a['input_sha']
                    replay[key]=a['logits']
                else:jobs[key]=request
    assert len(replay)==800 and len(jobs)==4800
    save(HOME/'replay.json',replay,True)
    freeze_jobs(HOME/'four',jobs,['twins/pairs.sha256','twins/questions.py','twins/replay.json',
        'crow/evidence_neural.json','crow/evidence_mel.json','crow/questions.py','docs/twins.md','crow/locked.sha256'])


def two():
    check(HOME/'pairs.sha256')
    from metrics import reference,letters
    rows=jread(D/'crow-description.json')
    y=letters(rows,reference(rows))
    options={r['id']:re.split(r'(?m)^([A-D])\) ',r['question'])[2+2*LETTERS.index(c)].strip()
             for r,c in zip(rows,y,strict=True)}
    jobs={};valid=[]
    pairs=jread(HOME/'pairs.json')
    for sid,j,k,data in evidence():
        choices=[options[z] for z in pairs[sid]['ids']]
        if len(set(choices))<2:continue
        if j==0:valid.append(sid)
        for n in range(2):
            question=Q2+f'A) {choices[n]}\nB) {choices[1-n]}\nAnswer with one letter (A or B).'
            for method in TWO:
                prompt='Acoustic observations\n'+data[method]+'\n\n'+question
                jobs[k+'|'+method+'|'+str(n)]=task(prompt,'AB',SYSTEM)
    save(HOME/'eligible.json',valid)
    assert len(jobs)==len(valid)*len(TWO)*4
    print('two-way distinct labels',len(valid),'excluded',len(pairs)-len(valid))
    freeze_jobs(HOME/'two',jobs,['twins/eligible.json','twins/pairs.sha256','twins/questions.py',
          'twins/four/inputs.sha256','crow/evidence_decoder.json','docs/twins.md','metrics.py'])


if __name__=='__main__':
    for arg in sys.argv[1:]:{'pair':pair,'four':four,'two':two}[arg]()
