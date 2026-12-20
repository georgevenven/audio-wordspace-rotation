"""Expose exactly one vector per audio item, retaining a fixed text template."""
from vectors import *
from scipy.fft import dct
from functools import lru_cache

B=ROOT/'induction'
DIM=6656
NO_AUDIO_DIM=5632
CODES='ABCD'
def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-8)
def independent(x,mode):
    # This is the only optional operation that touches the collection of reference clips.
    assert len(x)==5
    if mode=='independent':return x
    if mode=='centered':return unit(x-x[:4].mean(0))
    raise ValueError(mode)
def make_prompt(style,repeats):
    slot=' @'*repeats
    if style=='instruction':
        prompt='Four codes are assigned to four letters. Which code is most like the last code? Reply with the letter.\n'
        prompt+='\n'.join(c+' |'+slot for c in CODES)+'\nLast code |'+slot
        return render(prompt),list(CODES)
    if style=='copy':
        q='Look up the last key in this list. Keys may have slight noise. Complete the pattern with its value, one letter only.'
        prefix='\n'.join(slot+' '+c for c in CODES)+'\n'+slot
    elif style=='table':
        q='Complete the last entry by using the nearest matching key. Give its label only.'
        def row(s):return 'Key'+slot+' =' + s
        prefix='\n'.join(row(' '+c) for c in CODES)+'\n'+row('')
    else:raise ValueError(style)
    return render(q,prefix=prefix),[' '+c for c in CODES]
@lru_cache(maxsize=48)
def choice(seed):
    rng=np.random.default_rng(8731355+seed)
    return rng.permutation(DIM),rng.choice(np.array([-1.,1.],'f'),DIM)
def mix(x,seed):
    # A padded orthonormal transform. Pairwise inner products are preserved exactly up to roundoff.
    n,k=x.shape;assert 0<k<=DIM
    perm,sign=choice(seed)
    y=np.zeros((n,DIM),'f');y[:,perm[:k]]=x*sign[:k]
    return dct(y,norm='ortho',axis=-1)
class Reader(Vectors):
    def __init__(self):
        super().__init__()
        rng=np.random.default_rng(35188)
        ids=rng.choice(np.arange(1024,195000),size=1024,replace=False)
        space=self.embed(ids)
        self.natural=np.median(np.linalg.norm(space,axis=1)).item()
        self.directions=unit(space-space.mean(0))
        assert self.directions.shape==(1024,DIM)
        print('Median of 1024 sampled native norms',self.natural)
    @lru_cache(maxsize=20)
    def blank(self,style,repeats):
        raw,letters=make_prompt(style,repeats)
        tokens=self.toks(raw)
        positions=np.flatnonzero(tokens==self.token(' @'))
        assert len(positions)==5*repeats,(style,repeats,positions)
        return self.embed(tokens),positions,[self.token(c) for c in letters],H(raw)
    def project(self,x,seed,space):
        y=mix(x,seed)
        if space=='isometry':return y
        if space=='native':
            # Unsupervised random coefficients on native Glimmer words. No examples in this basis.
            return unit(y[:,:len(self.directions)]@self.directions)
        raise ValueError(space)
    def call(self,x,config,seed=0,broken=False):
        assert x.ndim==2 and len(x)==5 and np.isfinite(x).all()
        n=config['repeats']
        start,where,keys,sha=self.blank(config['style'],n)
        if config['space']=='discrete':
            # Ordinary unrelated code words in place of vectors. Used only for synthetic sanity checks.
            embedded=self.embed([self.token(word) for word in [' lake',' salt',' rope',' tank']])
            values=embedded[np.argmax(x,axis=1)]
            assert n==1
        else:
            values=[]
            for j in range(n):
                step=seed*10+j
                v=self.project(x,step,config['space'])
                if broken:v[-1]=self.project(x[-1:],step+50000,config['space'])[0]
                values.append(v)
            values=np.stack(values,axis=1).reshape(5*n,DIM)
            values*=self.natural*config['gain']
        h=start.copy()
        h[where]=values
        logits=self.forward(h)
        a=logits[keys].astype(float)
        return dict(top=CODES[int(np.argmax(a))],symbols=list(CODES),logits=a.tolist(),input_sha=sha,
                    vector_sha=H(h.tobytes()),signal_sha=H(np.ascontiguousarray(x,dtype='f').tobytes()),
                    tokens=len(h),logmass=float(np.logaddexp.reduce(a)-np.log(np.exp(logits-logits.max()).sum(dtype=np.float64))-logits.max()))

