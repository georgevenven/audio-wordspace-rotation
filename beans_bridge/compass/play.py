"""Bind unlabeled human speech to artificial references. All map questions reuse exactly those vectors."""
from speech import *
import sys
sys.path.insert(0,str(ROOT/'induction'))
from carrier import *
from itertools import permutations

THINGS=['apple','bell','hat','key']
CHECK_KEYS=['lake','salt','rope','tank']
BOARDS=list(permutations(range(4)))
ROUTES=['s100','s101','s102','cycle','broken','raw','map','remap','map_broken']

def board(k):
    return BOARDS[int(rank('compass-board',k),16)%len(BOARDS)]
def relabel(b):
    return tuple((j+1)%4 for j in b)
def situation(b,word=None):
    slots=['@']*5 if word is None else CHECK_KEYS+[CHECK_KEYS[word%4]]
    up,right,down,left=[THINGS[i] for i in b]
    links='\n'.join(f' {k} = {d}' for k,d in zip(slots[:4],LEX,strict=True))
    if word is not None and word>=4:
        return (f'You start at the center of a map. Move one cell. Answer with the object you land on.\n'
                f'Map (top row first):\n. | {up} | .\n{left} | center | {right}\n. | {down} | .\n'
                f'Move direction: {LEX[word%4]}')
    return (f'You start at the center of a map. Use the direction of the key nearest to the move key. '
            f'The match may be approximate. Move one cell. Answer with the object you land on.\n'
            f'Map (top row first):\n. | {up} | .\n{left} | center | {right}\n. | {down} | .\n'
            f'Direction keys:\n{links}\nMove key: {slots[-1]}')

def board_setup(reader,b,word=None):
    msg=render(situation(b,word),prefix='Object:')
    t=reader.toks(msg);loc=np.flatnonzero(t==reader.token(' @'))
    assert len(loc)==(5 if word is None else 0)
    keys=[reader.token(' '+w) for w in THINGS]
    return t,loc,keys,H(msg)

class Compass(Reader):
    @lru_cache(maxsize=24)
    def grid(self,b):
        return board_setup(self,b)
    def move(self,x,cfg,b,broken=False,word=None):
        ids,loc,keys,sha=self.grid(b) if word is None else board_setup(self,b,word)
        h=self.embed(ids)
        if word is None:
            assert cfg['repeats']==1
            v=self.project(x,1000,cfg['space'])
            if broken:v[-1]=self.project(x[-1:],51000,cfg['space'])[0]
            h[loc]=v*(self.natural*cfg['gain'])
        a=self.forward(h)[keys].astype(float)
        return dict(top=CODES[np.argmax(a)],logits=a.tolist(),symbols=list(CODES),input_sha=sha,tokens=len(h),
                    signal_sha=H(np.ascontiguousarray(x,dtype='f').tobytes()),vector_sha=H(h.tobytes()))

def cases():
    with np.load(J/'vectors.npz') as f:
        ref=f['dictionary']
        for k,y in zip(f['keys'],f['samples'],strict=True):
            x=np.vstack([ref,y])
            centered=independent(x,'centered')
            for arm in ROUTES:
                b=board(str(k))
                if arm=='remap':b=relabel(b)
                h=x if arm=='raw' else centered
                if arm=='cycle':h=np.vstack([np.roll(h[:4],1,axis=0),h[4]])
                yield (str(k),arm),h,b

def settings():
    for root,name in [(B,'simulation-inputs'),(B,'selection'),(J,'design'),(J,'vectors')]:
        check(root/(name+'.sha256'))
    return jread(B/'selection.json')['chosen']['1']['options']

def prepare():
    from token_check import Vocabulary
    cfg=settings();print('fixed',cfg)
    with Vocabulary() as v:
        for b in BOARDS:
            for w in [None,*range(8)]:board_setup(v,b,w)
    n=sum(1 for _ in cases())
    assert n==len(ROUTES)*1639
    print(n,'calls plus',8*len(BOARDS),'text checks')
    freeze(J/'inputs.sha256',[J/'design.sha256',J/'vectors.sha256',B/'selection.sha256',
        B/'simulation-inputs.sha256',Path(__file__),J/'grade.py'])

def read():
    dest=J/'answers.jsonl';out={}
    if dest.exists():
        for r in map(json.loads,dest.read_text().splitlines()):
            k=tuple(r['key'])
            assert k not in out and r['top']==CODES[np.argmax(r['logits'])]
            out[k]=r
    return out

def verify():
    output=read();seen=set()
    for k,x,b in cases():
        if k not in output:continue
        seen.add(k)
        assert list(b)==output[k]['board']
        assert output[k]['signal_sha']==H(np.ascontiguousarray(x,dtype='f').tobytes())
    assert seen==set(output)
    return output

def sanity(reader,cfg):
    answers=[]
    for i,b in enumerate(BOARDS):
        for w in range(8):
            item=reader.move(np.eye(4,dtype='f'),cfg,b,word=w)
            answers.append(dict(index=i,kind='key' if w<4 else 'direction',direction=w%4,gold=CODES[b[w%4]],**item))
    store(J/'text.json',answers)
    print('exact text map',np.mean([r['top']==r['gold'] for r in answers]))

def main():
    check(J/'inputs.sha256')
    cfg=settings()
    prior=verify()
    with Compass() as reader,(J/'answers.jsonl').open('a',buffering=1) as out:
        if not (J/'text.json').exists():sanity(reader,cfg)
        for i,(k,x,b) in enumerate(cases(),1):
            if k in prior:continue
            arm=k[1]
            if arm in ['map','remap','map_broken']:
                r=reader.move(x,cfg,b,broken=arm=='map_broken')
            else:
                seed=int(arm[1:]) if arm in ROUTES[:3] else 100
                r=reader.call(x,cfg,seed,broken=arm=='broken')
            print(json.dumps(dict(key=k,board=b,**r),allow_nan=False,separators=(',',':')),file=out)
            if i%256==0:print('compass',i,reader.report(),flush=True)
    outputs=verify()
    assert len(outputs)==1639*len(ROUTES)
    freeze(J/'answers.sha256',[J/'inputs.sha256',J/'answers.jsonl',J/'text.json'])
    print('Locked',len(outputs))
if __name__=='__main__':
    if 'prepare' in sys.argv:prepare()
    else:main()
