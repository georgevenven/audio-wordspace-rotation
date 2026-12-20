"""Class-specific attribution from a smoothed derivative of the actual Perch head."""
from replay import *

class Trace:
    def __init__(self,n):
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
        self.net=Replay()
        self.x=torch.randn((n,500,128),device='cuda')*.04
        self.dir=torch.randn((n,4,1536),device='cuda')*.1
        self.x.requires_grad_(True)
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):self.step()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out=self.step()
    def step(self):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z=self.net.embedding(self.x)
        m=match(z.float(),self.dir)
        # Include secondary detections. Half the derivative comes from the maximum,
        # with half distributed over other high-activation time and frequency cells.
        score=.5*(m.amax(1)+.38*torch.logsumexp(m/.38,dim=1))
        g,=torch.autograd.grad(score.sum(),self.x)
        return g
    def __call__(self,x,direction):
        assert x.shape==self.x.shape and direction.shape==self.dir.shape
        with torch.no_grad():
            self.dir.copy_(direction)
            self.x.copy_(x)
            self.graph.replay()
            return self.out.clone()

def test(n):
    p=locate(jread(D/(T3[0]+'.json'))[2]['paths'][0])
    w,a,b=head()
    with np.load(ROOT/'cache/t3'/(p.stem+'.npz')) as f:
        v=f['l'];ix=v.max(0).argsort()[::-1][:n]
    g=Trace(n)
    i=v[:,ix[0]].argmax()
    y=torch.tensor(windows(p,30)[0][i],device='cuda').repeat(n,1)
    x=g.net.spectrogram(y)
    coeff=torch.tensor(w[ix]*a[ix,:,None],device='cuda')
    grad=g(x,coeff)
    assert grad.isfinite().all()
    x2=x.detach().clone().requires_grad_()
    m=match(g.net.embedding(x2),coeff)
    score=.5*(m.amax(1)+.38*torch.logsumexp(m/.38,dim=1))
    ref,=torch.autograd.grad(score.sum(),x2)
    cos=F.cosine_similarity(ref.flatten(1),grad.flatten(1))
    print('cosine with float32',cos.tolist())
    print('identical repeat',torch.equal(grad,g(x,coeff)),'max MB',torch.cuda.max_memory_allocated()/1e6)
    t=time.monotonic()
    for _ in range(64):
        g(x,coeff)
    torch.cuda.synchronize()
    print('ms/view',round(1000*(time.monotonic()-t)/(n*64),2))
    assert cos.median()>.94
if __name__=='__main__':test(int(sys.argv[1]))
