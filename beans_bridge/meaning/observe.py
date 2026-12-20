"""Stage the same per-recording note sequence for any zero-shot prompt."""
from common import *
from more import CALLS
import notation
import numpy as np,csv,sys,time
from concurrent.futures import ThreadPoolExecutor
M=ROOT/'meaning'
CATS=['alarm call','flight call','begging call','song','call']
T1CAP='t1-caption'
T2CAP='t2-captioning'
BEHAV='t2-behavior'
DESC='t1-description-mcq'
TABLE=list(csv.DictReader((BASE/'beans_gap/perch/groups.csv').open()))
BN=dict(x.split('_',1) for x in (ROOT/'sources/bn_labels.txt').read_text().splitlines() if '_' in x)
def records(t):return jread(D/(t+'.json'))
def stem(r):return Path(r['paths'][0]).stem
def better():
    scores=jread(I/'offset_recovery.json')
    return all(scores[t]['aligned']['within_two']>scores[t]['decoder']['within_two'] for t in ['crow-description',DESC])
def species(f):
    with np.load(ROOT/'cache/t2'/(f+'.npz')) as d:logits=d['l']
    rating=.75*logits.max(0)+.25*logits.mean(0)
    names=[]
    for i in rating.argsort()[-3:][::-1]:
        name=TABLE[i]['name']
        if name in BN:name+=' ('+BN[name]+')'
        names.append(f'{name} {rating[i]:.1f}')
    return 'Possible sources from a frozen sound recognizer, strongest first. '+', '.join(names)+'.'
def shifted(f):
    with np.load(ROOT/'cache/general'/(f+'.npz')) as d:z=d['z'].astype('f')
    m=np.load(ROOT/'cache/offsets'/(f+'.npy')).astype('f')
    return notation.describe(m,z)
def build(f,subset):
    info={}
    if subset=='wide':info['species']=species(f)
    if (ROOT/'cache/offsets'/(f+'.npy')).exists():info['aligned']=shifted(f)
    return f,info
def main(subset):
    tasks=[DESC,T1CAP] if subset=='core' else CALLS+[BEHAV,T2CAP]
    files=sorted({stem(r) for t in tasks for r in records(t)})
    dest=ROOT/'cache'/('meaning-'+subset)
    dest.mkdir(exist_ok=True)
    todo=[f for f in files if not (dest/(f+'.json')).exists()]
    start=time.time()
    use_aligned=better()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,(f,v) in enumerate(pool.map(lambda f:build(f,subset),todo),1):
            if use_aligned:assert 'aligned' in v,f
            if subset=='wide':assert 'species' in v,f
            save(dest/(f+'.json'),v,True)
            if i%500==0 or i==len(todo):print(i,'/',len(todo),round(time.time()-start,1),'s',flush=True)
    result={s:jread(dest/(s+'.json')) for s in files}
    if subset=='wide':
        for f,x in result.items():assert 'species' in x
    save(M/(subset+'.json'),result,True)
    print(subset,'records',len(result),'use multiple views',use_aligned)
if __name__=='__main__':main(sys.argv[1])
