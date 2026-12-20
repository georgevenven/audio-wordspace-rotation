"""Local Glimmer prefill from a matrix of continuous inputs plus ordinary greedy decoding."""
import ctypes as ct
from functools import lru_cache
import time

import numpy as np
from scipy.special import logsumexp

from common import ROOT,H
from vectors import Vectors,gguf,MODEL

FP,IP = ct.POINTER(ct.c_float),ct.POINTER(ct.c_int)
F = ROOT/'syllables'


class Stream(Vectors):
    def __init__(self,context=4096):
        self.context=context
        self.closed=False
        self.lib=lib=ct.CDLL(str(F/'local_decode.so'))
        lib.begin_model.argtypes=[ct.c_char_p,ct.c_int]
        lib.tokenize.argtypes=[ct.c_char_p,IP,ct.c_int,ct.c_bool]
        lib.piece.argtypes=[ct.c_int,ct.c_char_p,ct.c_int]
        lib.is_end.argtypes=[ct.c_int]
        lib.infer.argtypes=[IP,ct.c_int,FP]
        lib.start_frames.argtypes=[FP,ct.c_int,ct.c_int,FP]
        lib.generate_frames.argtypes=[ct.c_int,ct.c_int,IP]
        self.n=lib.begin_model(str(ROOT/'models'/MODEL).encode(),context)
        assert self.n==202048
        self.previously=self.tokens=self.calls=self.cached=0
        self.out=np.empty(self.n,dtype='f')
        self.out_ptr=self.out.ctypes.data_as(FP)
        self.reader=gguf.GGUFReader(str(ROOT/'models'/MODEL))
        self.emb=next(x for x in self.reader.tensors if x.name=='token_embd.weight')
        self.dim=6656
        self.t0=time.monotonic()

    @lru_cache(maxsize=40)
    def arrangement(self,raw):
        ids=self.toks(raw)
        spots=np.flatnonzero(ids==self.token(' @'))
        return self.embed(ids),spots

    def fill(self,raw,slots):
        base,spots=self.arrangement(raw)
        assert slots.shape==(len(spots),self.dim) and slots.dtype==np.float32
        x=base.copy()
        x[spots]=slots
        np.testing.assert_array_equal(x[spots],slots)
        return x

    def forward(self,x):
        assert x.ndim==2 and x.shape[1]==self.dim
        x=np.ascontiguousarray(x,dtype=np.float32)
        code=self.lib.start_frames(x.ctypes.data_as(FP),*x.shape,self.out_ptr)
        assert code==0 and np.isfinite(self.out).all(),code
        self.calls+=1
        self.tokens+=len(x)
        return self.out

    def decode(self,x,limit):
        result=self.forward(x)
        winner=int(result.argmax())
        maxprob=float(np.exp(result[winner]-logsumexp(result.astype(float))))
        output=np.full(limit,-1,np.int32)
        count=self.lib.generate_frames(len(x),limit,output.ctypes.data_as(IP))
        assert 1<=count<=limit and output[0]==winner,count
        ids=output[:count].tolist()
        end=bool(self.lib.is_end(ids[-1]))
        self.tokens+=count-1
        assert end or count==limit
        answer=b''.join(self.piece(i) for i in (ids[:-1] if end else ids)).decode(errors='replace')
        return dict(sha=H(x.tobytes()),input_length=len(x),generated=count,ended=end,
                    tokens=ids,answer=answer,first_probability=maxprob)
