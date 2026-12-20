"""Differentiable, parameter-frozen Perch 2.0 replay for local attribution.
Only uses constants in the original public ONNX file. Verifies against the native graph.
"""
from perch import *
import torch
from torch.nn import functional as F
sys.path.append(ALTER)
import onnx
from onnx.numpy_helper import to_array
from onnx.helper import get_attribute_value

class Replay:
    def __init__(self):
        assert hashfile(MODEL)=='bf0c8467a924cb074663970ca4a0ab1e143602121930209657d0dff5d5cefa1f'
        g=onnx.load(str(MODEL)).graph
        weights={t.name:to_array(t) for t in g.initializer}
        def const(name):return torch.tensor(weights[name],device='cuda')
        assert np.array_equal(weights[g.node[1].input[1]].reshape(640,640),np.eye(640))
        self.hann=const(g.node[4].input[0])
        self.mel=const(g.node[9].input[1])
        self.freq=(torch.arange(513,device='cuda')*31.25@self.mel)/self.mel.sum(0)
        self.ops=[]
        self.params={}
        assert g.node[12].output[0]=='spectrogram' and g.node[1123].output[0]=='spatial_embedding'
        i=13
        while i<=1123:
            node=g.node[i]
            kind=node.op_type
            inputs=list(node.input)
            attrs={a.name:get_attribute_value(a) for a in node.attribute}
            if kind=='Neg':
                # ONNX exports σ(x) as four scalar primitives.
                a,b,node=g.node[i+1:i+4]
                assert (a.op_type,b.op_type,node.op_type)==('Exp','Add','Div')
                assert weights[node.input[0]]==1
                kind='Sigmoid'
                i+=3
            if kind=='Conv':
                u,l,d,r=attrs.get('pads',[0,0,0,0])
                assert attrs['dilations']==[1,1]
                attrs=(tuple(attrs['strides']),(l,r,u,d),attrs['group'])
            if kind in ['Unsqueeze','ReduceSum']:
                attrs=(tuple(weights[inputs.pop()].tolist()),bool(attrs.get('keepdims')))
            if kind=='Transpose':attrs=tuple(attrs['perm'])
            for name in inputs:
                if name in weights and name not in self.params:self.params[name]=const(name)
            self.ops.append((node.output[0],kind,inputs,attrs))
            i+=1

    def spectrogram(self,audio):
        x=F.pad(audio,(160,160)).unfold(1,640,320)
        bins=torch.fft.rfft(x*self.hann,n=1024).abs()
        return (bins@self.mel).clamp(min=1e-5).log()*.1

    def embedding(self,spec):
        vals={**self.params,'spectrogram':spec}
        for out,op,keys,attr in self.ops:
            x=vals[keys[0]]
            if op=='Transpose':y=x.permute(attr)
            elif op=='Sigmoid':y=x.sigmoid()
            elif op=='MatMul':y=x@vals[keys[1]]
            elif op=='Mul':y=x*vals[keys[1]]
            elif op=='Div':y=x/vals[keys[1]]
            elif op=='Add':y=x+vals[keys[1]]
            elif op=='ReduceSum':y=x.sum(dim=attr[0],keepdim=attr[1])
            elif op=='Unsqueeze':
                y=x
                for axis in attr[0]:y=y.unsqueeze(axis)
            elif op=='Conv':
                stride,pad,groups=attr
                l,r,u,d=pad
                padding=(u,l)
                if l!=r or u!=d:
                    x=F.pad(x,pad)
                    padding=0
                y=F.conv2d(x,vals[keys[1]],vals[keys[2]],stride,padding,groups=groups)
            else:raise ValueError(op)
            vals[out]=y
        return vals['spatial_embedding']

def match(z,coeff):
    # One chosen class per example, four learned prototypes.
    u=z.flatten(1,2)
    u=u/(torch.linalg.vector_norm(u,dim=-1,keepdim=True)+1e-5)
    return torch.bmm(u,coeff.transpose(1,2))

def verify():
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    rt=session(False)
    paths=[locate(r['paths'][0]) for r in jread(D/(T3[0]+'.json'))[:6]]
    y=np.stack([windows(p,30)[0][0] for p in paths])
    mf,z,l=rt.run(['spectrogram','spatial_embedding','label'],{'inputs':y})
    net=Replay()
    x=net.spectrogram(torch.tensor(y,device='cuda')).requires_grad_()
    h=net.embedding(x)
    w,a,b=head()
    ix=l.argmax(1)
    weights=torch.tensor(w[ix]*a[ix,:,None],device='cuda')
    value=match(h,weights).amax(1).sum(1)+torch.tensor(b[ix],device='cuda')
    grad,=torch.autograd.grad(value.sum(),x)
    mae=np.abs(x.detach().cpu().numpy()-mf)
    error=np.linalg.norm(h.detach().cpu().numpy()-z)/np.linalg.norm(z)
    delta=np.max(abs(l.max(1)-value.detach().cpu().numpy()))
    print('log spectrogram MAE, max',mae.mean(),mae.max(),'relative embedding error',error,'logit max error',delta)
    print('grad norm',grad.norm().item(),'memory MB',torch.cuda.max_memory_allocated()/1.e6)
    assert mae.mean()<1e-5 and error<.003 and delta<.02
    assert torch.isfinite(grad).all() and grad.norm()>0
    # Compare a directional derivative through both the convnet and the class head.
    direction=grad/grad.norm()
    with torch.no_grad():
        expected=grad.norm().item()
        def score(m):return match(net.embedding(m),weights).amax(1).sum()
        obs=((score(x+.004*direction)-score(x-.004*direction))/.008).item()
    print('finite difference',obs,'analytic',expected)
    assert abs(obs/expected-1)<.04
if __name__=='__main__':verify()
