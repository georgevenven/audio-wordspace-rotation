"""Three independent acoustic encoders see the same foreground and ambient controls."""
from filterbank import *
import torch
from scipy.signal import resample_poly
sys.path.insert(0,str(T))
sys.path.insert(0,str(ROOT/'sequence'))
import aves,perch,features
NETWORKS=['Perch','Dasheng','AVES']
@torch.inference_mode()
def encode(kind,model,batch):
    batch=batch*.25
    if kind=='Perch':
        y=np.pad(batch,((0,0),(0,160000-batch.shape[-1])))
        z=model.run(['spatial_embedding'],{'inputs':y})[0]
        return z.mean(2)
    y=torch.as_tensor(resample_poly(batch,1,2,axis=1).copy(),device='cuda')
    if kind=='Dasheng':return model(y).cpu().numpy()
    assert kind=='AVES'
    layers=model.extract_features(y)[0]
    return torch.stack([layers[5],layers[8],layers[11]],1).cpu().numpy()
def main(name):
    assert name in NETWORKS
    check(FOCUS/'waveforms.sha256')
    audio=jread(FOCUS/'waveforms.json')
    torch.set_num_threads(2)
    if name=='Perch':model=perch.session()
    elif name=='Dasheng':model=features.load_pretrained().eval().cuda()
    else:model=aves.load_model('aves-base-all')
    out=DEST/name
    out.mkdir(exist_ok=True)
    start=time.time()
    for t in TYPES:
        todo=[p for p in paths(t) if not (out/(p.stem+'.npy')).exists()]
        for j in range(0,len(todo),3):
            items=todo[j:j+3]
            files=[DEST/(p.stem+'.npy') for p in items]
            assert all(hashfile(f)==audio[f.stem] for f in files)
            samples=np.stack([np.load(f) for f in files])
            n,k,L=samples.shape
            assert k==(4 if t=='gibbon' else 3)
            raw=samples.reshape(n*k,L)
            z=np.concatenate([encode(name,model,raw[i:i+6]) for i in range(0,len(raw),6)])
            z=z.astype('f2')
            assert len(z)==len(raw) and np.isfinite(z).all()
            for file,value in zip(files,z.reshape(n,k,*z.shape[1:])):
                save_as=out/file.name
                with save_as.with_suffix('.tmp').open('wb') as f:np.save(f,value)
                save_as.with_suffix('.tmp').replace(save_as)
            if j%90==0 or j+3>=len(todo):print(name,t,j+n,'/',len(todo),round(time.time()-start,1),'seconds',flush=True)
    evidence={key:hashfile(out/(key+'.npy')) for key in audio}
    store=FOCUS/(name+'.json')
    save(store,evidence,True)
    freeze(FOCUS/(name+'.sha256'),[FOCUS/'waveforms.sha256',Path(__file__),store,ROOT/'sequence/features.py',
                                  ROOT/'bridge/perch.py',T/'aves.py'])
if __name__=='__main__':main(sys.argv[1])

