"""Fixed unit vectors, difference directions and matched edit sensitivities. No label files."""
from pathlib import Path
import sys,json
from hashlib import sha256
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from pairs import BANK,HELD,AXES
ENCODERS=['song','perch','mel']
EDITS=['reverse','shuffle_50ms','flatten_level','pitch_up_20pct','remove_below_1k','remove_1_to_2k','remove_2_to_4k','remove_above_4k']
PAIRS=[(0,1),(2,3),(0,4),(0,5),(0,6),(0,7),(0,8),(0,9)]
WEIGHTS=np.array([.50,.24,.13,.13])
def read(p):return json.loads(p.read_text())
def unit(x):
    s=np.linalg.norm(x,axis=-1,keepdims=True)
    assert np.all(s>1e-10)
    return x/s
def representation(x,mu):
    y=unit(x.astype(np.float64)-mu)
    if x.shape[-2]==1:return y[...,0,:]
    assert x.shape[-2]==4
    return (y*np.sqrt(WEIGHTS[:,None])).reshape(*x.shape[:-2],-1)
def decile(a,reference):
    assert a.ndim==reference.ndim==2 and a.shape[1]==reference.shape[1]
    return np.stack([np.minimum(9,(np.searchsorted(np.sort(r),s,side='right')*10)//len(r))
                     for s,r in zip(a.T,reference.T)],axis=1)
def metadata():
    paths=[r['path'] for r in read(ROOT/'manifest.json')]+read(ROOT/'reference.json')
    facts=[]
    for i,p in enumerate(paths):
        with np.load(ROOT/'audio'/f'{i:04}.npz') as z:
            assert str(z['path'])==p
            facts.append(dict(path=p,digest=str(z['digest']),start=int(z['start'])/16000,available=int(z['raw_len'])/16000,
                         duration=(min(80000,int(z['raw_len']))//800)/20,direct=z['direct'].tolist(),silent=bool(z['silent'])))
    assert len(facts)==len({x['digest'] for x in facts})==608
    (ROOT/'facts.json').write_text(json.dumps(facts,indent=1)+'\n')
    return facts
def raw(name,items):
    def fetch(stem,digest):
        f=ROOT/'outputs'/(('p' if name=='perch' else 's')+stem+'.npz')
        with np.load(f) as z:
            assert str(z['digest'])==digest,(f,digest)
            v=z[name]
        if name=='perch':v=v[:,None,:]
        assert np.isfinite(v).all()
        return v
    real=np.stack([fetch(f'{i:04}',v['digest']) for i,v in enumerate(items)])
    synthetic=np.stack([fetch(f'syn{j*(BANK+HELD)+i:04}',f'{tag}/{i}') for j,tag in enumerate(AXES)
                       for i in range(BANK+HELD)])
    synthetic=synthetic.reshape(8,BANK+HELD,2,*real.shape[2:])
    assert real.shape[:2]==(608,10)
    return real,synthetic
def build(name,items):
    real,syn=raw(name,items)
    mu=real[480:,0].mean(0,dtype=float)
    ref=representation(syn,mu)
    delta=ref[:,:,1]-ref[:,:,0]
    directions=unit(delta[:,:BANK].mean(1))
    separation=(delta[:,BANK:]*directions[:,None,:]).sum(-1)
    matrix=np.einsum('ij,kbj->kbi',directions,delta[:,BANK:])
    del ref,delta,syn
    x=representation(real,mu)
    assert np.allclose(np.linalg.norm(x,axis=-1),1)
    axis=x[:,0]@directions.T
    changes=np.stack([1-(x[:,i]*x[:,j]).sum(1) for i,j in PAIRS],axis=1)
    assert np.isfinite(changes).all() and changes.min()>-1.e-9
    A=decile(axis[:480],axis[480:]);B=decile(changes[:480],changes[480:])
    assert A.shape==B.shape==(480,8)
    np.savez(ROOT/'state'/(name+'.npz'),raw_axis=axis,raw_change=changes,A=A,B=B,mean=mu,directions=directions,
             held=separation,held_all_axes=matrix,orig=x[:,0].astype('float32'))
    correct=(separation>0).sum(1)
    print(name,'matched held out pair orientations',correct.tolist(),int(correct.sum()),'of',HELD*len(AXES),flush=True)
    # Display cross-axis effects without screening out low-scoring axes.
    return dict(synthetic_correct=int(correct.sum()),per_axis=dict(zip(AXES,correct.tolist())),n_held=HELD*len(AXES),
                median_effect=dict(zip(AXES,np.median(separation,axis=1).tolist())),
                min_change=changes.min(0).tolist(),median_change=np.median(changes,axis=0).tolist(),
                max_change=changes.max(0).tolist(),mean_decile=np.r_[A.mean(0),B.mean(0)].tolist())
def main():
    items=metadata(); print('silent',sum(v['silent'] for v in items))
    sel=sys.argv[1:] or ENCODERS
    out={n:build(n,items) for n in sel}
    if set(sel)==set(ENCODERS):(ROOT/'synthetic.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':main()
