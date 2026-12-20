"""Five TTA views of a fixed encoder. Combine aligned decoder fields using patch position."""
from song import *
from more import CALLS
import time
CACHE=ROOT/'cache'
DEST=CACHE/'offsets'
SHIFTS=np.array([-12,-6,0,6,12])
PITCH=np.arange(128)
RAW=PITCH[None,:]+SHIFTS[:,None]
COEF=(np.sin(np.pi*((RAW%32)+.5)/32.)**2)*((RAW>=0)&(RAW<128))
COEF=(COEF/COEF.sum(0)).astype('f')
assert np.allclose(COEF.sum(0),1)
CORE=['crow-description','t1-description-mcq','zebra-description','t1-snr-regression','t1-snr-mcq','t1-caption']
WIDE=CALLS+['t2-behavior','t2-captioning']
def fields(f):
    src=CACHE/'general'/(f+'.npz')
    if not src.exists():src=CACHE/'crow-description'/(f+'.npz')
    with np.load(src) as q:return q['mel'].astype('f'),q['decoder'].astype('f')
def align(net,x,ordinary):
    shiftmax=max(abs(SHIFTS))
    pad=np.pad(x,((shiftmax,shiftmax),(0,0)),mode='reflect')
    blocks=np.stack([pad[shiftmax-i:shiftmax+128-i] for i in SHIFTS if i])
    z=embed(net,blocks)[1]
    y=np.concatenate((z[:2],ordinary[None],z[2:]),axis=0)
    same=y[np.arange(5)[:,None],np.clip(RAW,0,127)]
    return np.sum(same*COEF[:,:,None],axis=0)
def main(which):
    targets={'core':CORE,'wide':WIDE,'trial':['crow-description']}[which]
    DEST.mkdir(exist_ok=True)
    todo=list(dict.fromkeys(Path(r['paths'][0]).stem for t in targets for r in jread(D/(t+'.json'))))
    if which=='trial':todo=todo[:40]
    todo=[f for f in todo if not (DEST/(f+'.npy')).exists()]
    net=setup()
    start=time.time()
    for i,f in enumerate(todo,1):
        m,b=fields(f)
        assert m.shape==b.shape and m.shape[1]<=2000
        y=np.concatenate([align(net,m[:,t:t+1000],b[:,t:t+1000]) for t in range(0,m.shape[1],1000)],axis=1)
        assert y.shape==m.shape and np.isfinite(y).all()
        out=DEST/(f+'.npy')
        with out.with_suffix('.tmp').open('wb') as fh:np.save(fh,y.astype('f2'))
        out.with_suffix('.tmp').replace(out)
        if i in (1,10,len(todo)) or i%100==0:
            print(which,i,'/',len(todo),round(time.time()-start,1),'seconds',round(torch.cuda.max_memory_allocated()/1e6),'MB',flush=True)
if __name__=='__main__':main(sys.argv[1])
