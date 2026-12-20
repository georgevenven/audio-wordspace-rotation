"""All representations are from the very same five projected directions."""
from common import *
import sys
sys.path.insert(0,str(ROOT/'orient'))
from arrange import experiments,vocab,CASES
from rotate import random_rotation
from choices import task,freeze_jobs
from token_check import Vocabulary
from glimmer import render
import numpy as np

E=ROOT/'numbers'
ABC='ABCD'
ARMS=['coordinates','broken','pairwise','signed','positive','cycle']


def fmt(x):
    return f'{x:+.6f}'


def matrix(values):
    return '\n'.join(f'{k}  '+', '.join(fmt(z) for z in y) for k,y in zip(ABC+'X',values,strict=True))


def asks(x,frame):
    # The same 3-D coordinates underlie all arms. Re-expressing the points without 6653 zero directions is lossless.
    z=frame.place(x)
    w=frame.place(x,broken=True)
    rot=random_rotation(bytes.fromhex(H('blind axes')))
    u=z@frame.output.T@rot
    v=w@frame.output.T@rot
    d=x.astype('d')@x.astype('d').T
    np.testing.assert_allclose(u@u.T,d,atol=2.e-7)
    np.testing.assert_array_equal(u[:4],v[:4])
    sim=d[4,:4]
    for tag,value in [('coordinates',u),('broken',v)]:
        msg=('Each row gives the three coordinates of a unit vector. Which of A, B, C or D is nearest to X? '
             'Use Euclidean distance. Reply with the letter only.')
        y=np.round(value,6)
        yield tag,msg,matrix(value),int(np.linalg.norm(y[:4]-y[4],axis=1).argmin())
    msg='These are pairwise cosine similarities. Which of A, B, C or D is most similar to X? Larger is better. Reply with the letter only.'
    items=[]
    for j in range(1,5):
        for i in range(j):items.append(ABC[i]+' '+(ABC+'X')[j]+'  '+fmt(d[i,j]))
    yield 'pairwise',msg,'\n'.join(items),int(np.round(sim,6).argmax())
    for tag in ('signed','positive','cycle'):
        msg='Which of A, B, C or D has the largest similarity score to X? Reply with the letter only.'
        nums=[fmt(a) if tag=='signed' else str(round((1+a)*1000000)) for a in sim]
        if tag=='cycle':nums=nums[-1:]+nums[:-1]
        values='\n'.join(k+'  '+a for k,a in zip(ABC,nums))
        top=int(np.argmax([float(a) for a in nums]))
        yield tag,msg,values,(top-int(tag=='cycle'))%4


def make():
    check(ROOT/'orient/beans.sha256')
    methods={t:[] for t in ARMS}
    jobs={};audit={}
    mismatch=Counter()
    with Vocabulary() as v:
        for g,k,x,f in experiments('beans',vocab()):
            best=int(np.argmax(x[:4].astype(float)@x[4].astype(float)))
            rows={}
            for tag,hdr,rows_str,manual in asks(x,f):
                key=rank('match',k+tag)
                assert key not in jobs
                j=task(hdr+'\n'+rows_str)
                jobs[key]=j
                total=len(v.toks(render(j['prompt'])))
                spent=total-len(v.toks(render(hdr+'\n')))
                methods[tag].append((total,spent))
                if manual!=best:mismatch[tag]+=1
                rows[tag]=dict(key=key,top=manual,total=total,extra=spent)
            audit[k]=dict(domain=g,cosine=best,arms=rows)
    assert len(jobs)==640*len(ARMS)
    save(E/'readings.json',audit,True)
    print('ties or changes',dict(mismatch))
    for k,rows in methods.items():
        print(k,np.median(rows,axis=0),len(rows))
    freeze_jobs(E/'questions',jobs,['numbers/readings.json','numbers/prepare.py','numbers/compare_representations.py',
           'orient/beans.sha256','orient/arrange.py','orient/rotate.py','docs/numbers.md'])


if __name__=='__main__':make()
