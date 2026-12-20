"""Apply the same input transformation to natural and artificially generated sounds."""
from translate import K,STUDIES,ASK,fixed
from representation import single,pool,unit,TIMING,energy,dominant,regions
from synth import RATE,SIZES,REPS,render,program
from song import *
import time
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
VIEW=('song','mel')
TEMP=ROOT/'cache/sketch'
def columns(dest,ids,features):
    obj={'keys':np.array(ids)}
    for view in VIEW:
        obj[view]=np.stack([features[k][view] for k in ids])
    if dest.exists():
        with np.load(dest) as saved:
            assert np.array_equal(obj['keys'],saved['keys'])
            assert all(np.allclose(obj[key],saved[key],atol=1.e-5) for key in VIEW)
    else:np.savez(dest,**obj)
def natural():
    check(K/'programs/inputs.sha256')
    bank={}
    for group,rows in jread(K/'questions.json').items():
        folder='crow-description' if group=='crow' else 'general'
        for r in rows.values():
            k=r['sound']
            with np.load(ROOT/'cache'/folder/(k+'.npz')) as f:
                m=pool(f['mel'].T)
                h=f['z'].astype('f')
                if h.ndim==3:h=pool(h.reshape(len(h),-1))
                assert len(m)==len(h)
                bank[k]=single(h,m,group=='crow')
    print('natural clips',len(bank))
    dest=K/'natural.npz'
    columns(dest,sorted(bank),bank)
    freeze(K/'natural.sha256',[dest,K/'programs/inputs.sha256',Path(__file__),K/'representation.py',K/'synth.py',
            ROOT/'bridge/general.py',ROOT/'bridge/song.py'])

def parse():
    for tag in ['inputs','answers']:check(K/f'programs/{tag}.sha256')
    jobs=jread(K/'programs/jobs.json')
    table=defaultdict(dict)
    for line in (K/'programs/answers.jsonl').read_text().splitlines():
        r=json.loads(line)
        k,attr=r['key'].split('/')
        assert attr not in table[k] and r['symbols']==jobs[r['key']]['letters'] and SIZES[attr]==len(r['logits'])
        assert r['top']==r['symbols'][np.argmax(r['logits'])]
        table[k][attr]=r['logits']
    assert all(set(ASK)==set(t) for t in table.values()) and set(table)==set(jread(K/'catalog.json'))
    return table

def to_mel(args):
    settings,rep=args
    y=render(settings,rep)
    return spec(y,RATE)
def batch(net,mel):
    assert mel.shape[1:]==(128,601)
    out=[]
    for i in range(0,len(mel),4):
        z=embed(net,mel[i:i+4],decoder=False)
        out.extend(pool(h.astype('f2').reshape(len(h),-1)) for h in z)
    return out
def create(net,configs,central,executor):
    seq=list(executor.map(to_mel,enumerated(configs)))
    h=batch(net,np.stack(seq))
    return [single(a,pool(b.astype('f2').T),central) for a,b in zip(h,seq,strict=True)]
def enumerated(configs):
    return [(v,i) for i,v in enumerate(configs)]
def build():
    check(K/'natural.sha256')
    logits=parse();catalog=jread(K/'catalog.json')
    sounds={k:[program(x,r) for r in range(REPS)] for k,x in logits.items()}
    fixed(K/'sketches.json',sounds)
    lock=K/'synthesis.sha256'
    freeze(lock,[K/'sketches.json',K/'programs/answers.sha256',K/'natural.sha256'])
    folder=TEMP/hashfile(lock)[:16]
    folder.mkdir(exist_ok=True,parents=True)
    net=setup()
    t=time.monotonic();bank={}
    with ThreadPoolExecutor(max_workers=3) as pooler:
        for i,k in enumerate(sorted(sounds),1):
            dest=folder/(k+'.npz')
            if not dest.exists():
                reps=create(net,sounds[k],catalog[k]['source']=='crow call',pooler)
                vals={view:np.stack([item[view] for item in reps]) for view in VIEW}
                assert all(np.isfinite(x).all() for x in vals.values())
                with dest.with_suffix('.tmp').open('wb') as f:np.savez(f,**vals)
                dest.with_suffix('.tmp').replace(dest)
            with np.load(dest) as f:
                assert all(len(f[v])==REPS for v in VIEW)
                bank[k]={v:unit(f[v].mean(0)) for v in VIEW}
            if i%40==0 or i in (1,len(sounds)):
                print(i,'/',len(sounds),'descriptions',round(time.monotonic()-t,2),'sec',flush=True)
    columns(K/'dictionary.npz',sorted(bank),bank)
    freeze(K/'dictionary.sha256',[lock,K/'dictionary.npz'])
def verify():
    """Check different physical settings with no natural examples or predictions."""
    net=setup()
    base={k:0 for k in SIZES}
    base.update(peak=3)
    states=[];truth=[]
    for part in ['span','peak']:
        for kind in range(8):
            c=dict(base);c.update(span=4)
            c[part]=kind
            states.append(c);truth.append((part,kind))
    with ThreadPoolExecutor(max_workers=3) as pooler:
        low=list(pooler.map(to_mel,[(x,0) for x in states]))
        other=list(pooler.map(to_mel,[(x,1) for x in states]))
    for code in (low,other):
        assert np.isfinite(np.stack(code)).all()
    all_h=batch(net,np.stack(low+other))
    data=[single(x,pool(m.T),True) for x,m in zip(all_h,low+other,strict=True)]
    tests={}
    for view in VIEW:
        first,next_=np.split(np.stack([r[view] for r in data]),2)
        for j,k in enumerate(['span','peak']):
            s=slice(8*j,8*(j+1))
            which=np.argmax(next_[s]@first[s].T,axis=1)
            tests[view+'_'+k]=which.tolist()
    print(tests)
    save(K/'synthetic-test.json',tests)
if __name__=='__main__':{'test':verify,'natural':natural,'build':build}[sys.argv[1]]()
