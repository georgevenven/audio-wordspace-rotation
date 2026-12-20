"""Render the final SongMAE states by adjusting only a blank input for that recording.
No model parameters, language data, dataset statistics or labels are used in the search."""
from song import *
import time,math
def reproduce(net,x):
    # Keep padding in the convolutions, then crop off invalid keys before self-attention.
    b,h,t=x.shape
    y=torch.nn.functional.pad(x,(0,1000-t))[:,None]
    patch,_,_=net.core.conv_features(y)
    a=patch[:,:,:,:t].flatten(2).transpose(1,2)
    return net.core.encoder(a).reshape(b,4,t,384).transpose(1,2)
def solve(net,z,steps=96,verbose=False,ref=None,initial=None):
    net.core.requires_grad_(False);assert not any(p.requires_grad for p in net.core.parameters())
    b,t,n,c=z.shape
    z=torch.as_tensor(z,dtype=torch.float32,device=net.device)
    # Blank field with a quiet upper band outside of the input audio's sampling bandwidth.
    if initial is None:
        x=torch.zeros((b,128,t),device=net.device)
        x[:,101:]=-1.5
    else:x=(torch.as_tensor(initial,device=net.device,dtype=torch.float32)-net.mean)/net.std
    x.requires_grad_(True)
    scale=z.square().mean(dim=(1,2,3),keepdim=True).sqrt()
    opt=torch.optim.Adam([x],lr=.20,betas=(.85,.98),eps=1.e-7)
    started=time.time()
    for it in range(steps):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=.012+.19*.5*(1+math.cos(math.pi*it/steps))
        with torch.autocast(device_type='cuda',dtype=torch.float16):
            h=reproduce(net,x)
        diff=(h.float()-z)/scale
        error=diff.square().mean(dim=-1).sum()
        loss=error+.0025*(x[:,:,1:]-x[:,:,:-1]).square().sum()
        loss.backward()
        assert all(p.grad is None for p in net.core.parameters()) if it==0 else True
        opt.step()
        with torch.no_grad():
            x.clamp_(-4.0,3.15)
            if verbose and (it in [0,3,10,25,49,79,119] or it==steps-1):
                ln=[it+1,round(time.time()-started,2),round(error.item()/(b*t*n),5)]
                if ref is not None:
                    out=(x*net.std+net.mean).cpu().numpy()[:,:96,3:-3]
                    a=ref[:,:96,3:-3]
                    mask=a.max(axis=1)>-22;peak=np.abs(out.argmax(1)-a.argmax(1))
                    ln+=np.round([np.corrcoef(a.flat,out.flat)[0,1],np.mean(abs(a-out)),np.mean(abs(a-out)[a>-22]),(peak[mask]<=2).mean()],3).tolist()
                print(*ln,flush=True)
    assert torch.isfinite(x).all()
    return (x.detach()*net.std+net.mean).cpu().numpy()
def run(net,task='crow-description',batch=4,steps=448):
    source=ROOT/'cache'/task;out=ROOT/'cache'/(task+'-render')
    out.mkdir(exist_ok=True)
    todo=[p for p in sorted(source.glob('*.npz')) if not (out/(p.stem+'.npy')).exists()]
    start=time.time()
    for i in range(0,len(todo),batch):
        paths=todo[i:i+batch]
        z=np.stack([np.load(p)['z'] for p in paths])
        # Only the final-layer arrays from disk enter the readout.
        y=solve(net,z,steps=steps)
        for p,m in zip(paths,y):
            dest=out/(p.stem+'.npy')
            with dest.with_suffix('.tmp').open('wb') as f:np.save(f,m.astype('f4'))
            dest.with_suffix('.tmp').replace(dest)
        if not i%12 or i+batch>=len(todo):print(i+len(paths),'/',len(todo),round(time.time()-start,1),'s',round(torch.cuda.max_memory_allocated()/1e9,2),'GB',flush=True)
def pilot(net):
    from ruler import synth
    x=synth(4);z,dec=embed(net,x)
    with torch.inference_mode():
        re=reproduce(net,torch.as_tensor((x-net.mean)/net.std,device=net.device)).cpu().numpy()
        print('cropped masked replay',np.linalg.norm(z-re)/np.linalg.norm(z))
    solve(net,z.astype('f2'),steps=112,verbose=True,ref=x)
    print('peak GB',torch.cuda.max_memory_allocated()/1e9)
if __name__=='__main__':
    net=setup()
    if len(sys.argv)==1:pilot(net)
    else:run(net,*sys.argv[1:])
