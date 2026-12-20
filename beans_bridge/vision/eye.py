"""Direct MCQ inference with the Q4_K model's official vision projector, without a server."""
from glimmer import *
from PIL import Image,ImageDraw,ImageFont
PROJECTOR='mmproj-Muse-Glimmer-1.5-30B-INT4.gguf'
def render_image(prompt,system=None):
    assert '<|' not in prompt
    m=([dict(role='system',content=system)] if system else [])+[dict(role='user',content=[dict(type='image'),dict(type='text',text='\n'+prompt)])]
    raw=TMPL.render(messages=m,add_generation_prompt=True,current_date='2026-12-19',reasoning_effort='low',bos_token='<|begin_of_text|>')
    assert raw.count('<|patch|>')==1
    return raw+' to=user<|message|>'
class Vision(Glimmer):
    def __init__(self,context=4096,max_tokens=1024):
        self.context=context;self.closed=False
        self.lib=lib=ct.CDLL(str(ROOT/'tools/vision.so'))
        ip=ct.POINTER(ct.c_int);fp=ct.POINTER(ct.c_float)
        lib.begin_model.argtypes=[ct.c_char_p,ct.c_int]
        lib.tokenize.argtypes=[ct.c_char_p,ip,ct.c_int,ct.c_bool]
        lib.piece.argtypes=[ct.c_int,ct.c_char_p,ct.c_int]
        lib.infer.argtypes=[ip,ct.c_int,fp]
        lib.start_vision.argtypes=[ct.c_char_p,ct.c_int]
        lib.vision_infer.argtypes=[ct.c_char_p,ct.c_void_p,ct.c_int,ct.c_int,fp]
        self.n=lib.begin_model(str(ROOT/'models'/MODEL).encode(),context)
        assert self.n==202048,self.n
        assert lib.start_vision(str(ROOT/'models'/PROJECTOR).encode(),max_tokens)==0
        self.out=np.empty(self.n,dtype=np.float32)
        self.out_ptr=self.out.ctypes.data_as(fp)
        self.previously=0;self.tokens=0;self.calls=0;self.cached=0;self.t0=time.monotonic()
    def score_image(self,rgb,prompt,letters='ABCD',system=None):
        x=np.ascontiguousarray(rgb,dtype=np.uint8);h,w,d=x.shape;assert d==3
        raw=render_image(prompt,system)
        n=self.lib.vision_infer(raw.encode(),x.ctypes.data,w,h,self.out_ptr)
        assert 0<n<=self.context and np.isfinite(self.out).all(),n
        self.tokens+=n;self.calls+=1
        s=self.out[[self.token(c) for c in letters]].astype(float)
        return dict(input_sha=H(raw),image_sha=H(x.tobytes()),tokens=n,symbols=list(letters),logits=s.tolist(),
                    top=letters[int(s.argmax())],logmass=float(np.logaddexp.reduce(s)-np.log(np.sum(np.exp(self.out-self.out.max()),dtype=np.float64))-self.out.max()))
    def close(self):
        if not self.closed:self.lib.stop_vision()
        super().close()
def test():
    question='What color is the circle? A) red B) green C) blue D) yellow. Respond with just the letter.'
    with Vision() as g:
        for i,color in enumerate(['#dd1515','#00bb20','#3083ff','#efde13']):
            im=Image.new('RGB',(756,448),'white')
            draw=ImageDraw.Draw(im)
            draw.ellipse((218,64,538,384),fill=color)
            rec=g.score_image(im,question)
            print(i,rec['top'],rec['tokens'],np.round(soft(rec['logits']),5),flush=True)
            assert rec['top']=='ABCD'[i]
        print(g.report())
if __name__=='__main__':test()
