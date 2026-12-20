"""Localize class scores in the 10 ms Perch log spectrum. No reference answers."""
from derivative import *
from catalog import birds,rows,stem,SCENE_TASKS
from concurrent.futures import ThreadPoolExecutor
TARGET=ROOT/'cache/attribute'
BATCH=8

def load_audio(f):
    path=locate(f+'.wav')
    x,info=windows(path,30)
    with np.load(ROOT/'cache/t3'/(f+'.npz')) as z:
        assert np.array_equal(info['offsets'],z['offsets']) and z['samples']==info['samples']
    return x,info

def localize(trace,x,coef):
    count,width=x.shape
    assert width==160000
    k=len(coef)
    z=trace.net.spectrogram(x)
    bg=z.quantile(.20,dim=1,keepdim=True)
    rise=(z-bg).clamp(min=0)
    # In compressed log spectra, a small difference should have little influence.
    # Negative sensitivity can denote suppression of confusing neighbors.
    # Keep a fraction of its magnitude for the boundaries of a signal.
    weights=rise.square()/(rise+.035)
    scores=[]
    c=torch.arange(count*k,device='cuda')
    for index in c.split(BATCH):
        ii=F.pad(index,(0,BATCH-len(index)),value=0)
        it=ii//k
        d=coef[ii%k]
        a=z[it]
        g1=trace(a,d)
        g2=trace(a-.28*rise[it],d)
        pos=.5*(g1.relu()+g2.relu())+.11*(g1.abs()+g2.abs())
        product=(pos*weights[it]).reshape(BATCH,125,4,64,2).sum((2,4))
        scores.append(product[:len(index)])
    mat=torch.cat(scores).reshape(count,k,125,64)
    # Level for independent consistency checks without using the classifier derivative.
    energy=rise.reshape(count,125,4,64,2).amax((2,4))
    return mat,energy

def save_record(f,labels,info,mat,energy):
    assert np.isfinite(mat).all() and np.isfinite(energy).all()
    dest=TARGET/(f+'.npz')
    with dest.with_suffix('.part').open('wb') as fp:
        np.savez(fp,ids=labels,mat=mat.astype('f2'),exc=energy.astype('f2'),seconds=info['samples']/32000,starts=info['offsets']/32000)
    dest.with_suffix('.part').replace(dest)

def run(limit):
    complete=(S/'catalog.json').exists()
    catalog=jread(S/('catalog.json' if complete else 'primary.json'))
    TARGET.mkdir(exist_ok=True)
    # First run the characteristic and temporal questions. The rest are independent.
    files=list(dict.fromkeys(stem(r) for t in (SCENE_TASKS if complete else SCENES) for r in rows(t)))
    assert set(files)==set(catalog)
    paths=[f for f in files if not (TARGET/(f+'.npz')).exists()][:limit]
    w,a,b=head()
    coeff=torch.tensor(w*a[:,:,None],device='cuda')
    del w,a,b
    trace=Trace(BATCH)
    freq=trace.net.freq.cpu().numpy().reshape(-1,2).mean(-1)
    np.save(TARGET/'freq.npy',freq)
    began=time.time()
    seen=0
    with ThreadPoolExecutor(max_workers=3) as pool:
        for j in range(0,len(paths),12):
            block=paths[j:j+12]
            for step,(f,(y,info)) in enumerate(zip(block,pool.map(load_audio,block)),j+1):
                ids=[birds[s] for s in catalog[f]['scores']]
                c=coeff[ids]
                vals,nrg=localize(trace,torch.tensor(y,device='cuda'),c)
                save_record(f,ids,info,vals.cpu().numpy(),nrg.cpu().numpy())
                seen+=2*len(y)*len(ids)
                if step%60==0 or step==len(paths) or step in (1,10):
                    print(step,'/',len(paths),f[:5],seen,'derivatives',round(time.time()-began,1),'seconds',round(torch.cuda.max_memory_allocated()/1.e6),'MB',flush=True)
if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else None)
