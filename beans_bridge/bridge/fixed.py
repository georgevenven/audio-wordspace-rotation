"""Re-evaluate only the variable suffix. Never reuse any part of the previous variable input."""
import ctypes as ct
import sys
from pathlib import Path
import time
import numpy as np

from common import ROOT,H,freeze,save,check,jread,rank
from choices import run
from glimmer import Glimmer,render,MODEL
from token_check import Vocabulary

F=ROOT/'fixed'
BATCHES={'arcs':['arcs/examples','arcs/names'],
         'field':['field/pulse-jobs','field/dcase-jobs'],
         'zero':['zero/text/zf-indiv','zero/text/call-type','zero/text/lifestage']}


def manifest():
    F.mkdir(exist_ok=True)
    shared={}
    inputs=[]
    with Vocabulary() as vocab:
        for folders in BATCHES.values():
            for k in folders:
                p=ROOT/k
                check(p/'inputs.sha256')
                jobs=jread(p/'jobs.json')
                pre=None
                total=0
                for row in jobs.values():
                    raw=render(row['prompt'],row['system'],row['prefix'])
                    ids=vocab.toks(raw)
                    total+=len(ids)
                    # Even an identical complete question retains its own last position.
                    if pre is None:
                        pre=ids[:-1].copy()
                    else:
                        m=min(len(pre),len(ids)-1)
                        diff=np.flatnonzero(pre[:m]!=ids[:m])
                        pre=pre[:diff[0] if len(diff) else m]
                pre=pre[:len(pre)//16*16]
                assert len(pre)>0
                inputs.append(p/'inputs.sha256')
                selected=sorted(jobs,key=lambda t:rank('fixed-prefill',t))[:48]
                shared[k]=dict(token_ids=pre.tolist(),digest=H(pre.tobytes()),sample=selected,
                               rows=len(jobs),total_tokens=total)
                print(k,len(jobs),len(pre),'of',round(total/len(jobs),2),flush=True)
    target=F/'shared.json'
    if target.exists():
        assert shared==jread(target)
    else:
        save(target,shared)
    extra=[ROOT/k for k in ['docs/fixed-prefix.md','tools/static_link.sh','tools/static_prefix.cpp',
                            'tools/read.cpp','bridge/choices.py','bridge/glimmer.py','bridge/token_check.py']]
    freeze(F/'inputs.sha256',[target,Path(__file__),*extra,*inputs])


class Fixed(Glimmer):
    def __init__(self):
        self.context=4096
        self.closed=False
        self.lib=lib=ct.CDLL(str(ROOT/'tools/static_prefix.so'))
        i,f=ct.POINTER(ct.c_int),ct.POINTER(ct.c_float)
        lib.begin_model.argtypes=[ct.c_char_p,ct.c_int]
        lib.tokenize.argtypes=[ct.c_char_p,i,ct.c_int,ct.c_bool]
        lib.piece.argtypes=[ct.c_int,ct.c_char_p,ct.c_int]
        lib.infer.argtypes=[i,ct.c_int,f]
        lib.truncate_prefix.argtypes=[ct.c_int]
        self.n=lib.begin_model(str(ROOT/'models'/MODEL).encode(),self.context)
        assert self.n==202048
        self.out=np.empty(self.n,dtype=np.float32)
        self.out_ptr=self.out.ctypes.data_as(f)
        self.previously=self.tokens=self.calls=self.cached=0
        self.t0=time.monotonic()
        self.keep=None

    def reset(self,prefix=None):
        self.keep=None
        self.lib.clear_model()
        if prefix is not None:
            super().logits(prefix,True)
            self.keep=prefix

    def logits(self,ids,clear=False):
        if self.keep is None:
            return super().logits(ids,True)
        prefix=self.keep
        assert len(ids)>len(prefix) and np.array_equal(ids[:len(prefix)],prefix)
        if self.lib.truncate_prefix(len(prefix))!=0:
            raise RuntimeError('KV store could not restore fixed context')
        answer=super().logits(ids)
        if self.previously!=len(prefix):
            raise RuntimeError('Prefix length mismatch')
        return answer


def sample(net,jobs,ids,prefix):
    net.reset(prefix)
    t0=time.monotonic()
    result={k:net.score(**jobs[k]) for k in ids}
    return result,time.monotonic()-t0


def validate(net,k,profile,prefix):
    folder=ROOT/k
    check(folder/'inputs.sha256')
    jobs=jread(folder/'jobs.json')
    keys=profile['sample']
    full,normal_time=sample(net,jobs,keys,None)
    result=dict(n=len(keys),prefix_tokens=len(prefix),independent_seconds=normal_time)
    try:
        partial,fast_time=sample(net,jobs,keys,prefix)
        reverse,_=sample(net,jobs,keys[::-1],prefix)
        result.update(cached_seconds=fast_time,
                      order_mismatch=sum(partial[i]!=reverse[i] for i in keys),
                      top_changes=sum(partial[i]['top']!=full[i]['top'] for i in keys))
        delta=np.concatenate([np.subtract(partial[i]['logits'],full[i]['logits']) for i in keys])
        result.update(mean_abs=float(abs(delta).mean()),max_abs=float(abs(delta).max()))
        for i in keys:
            assert full[i]['input_sha']==partial[i]['input_sha'] and full[i]['tokens']==partial[i]['tokens']
        result['use_prefix']=result['order_mismatch']==0
        result.update(sample=partial,reference=full)
    except RuntimeError as exc:
        net.reset()
        result.update(error=str(exc),use_prefix=False,reference=full)
    print('validation',k,{name:v for name,v in result.items() if name not in ('sample','reference')},flush=True)
    return result


def execute(net,k):
    profile=jread(F/'shared.json')[k]
    pre=np.array(profile['token_ids'],dtype=np.int32)
    assert H(pre.tobytes())==profile['digest']
    name=F/k.replace('/','-')
    record=name.with_suffix('.json')
    if not record.exists():
        stats=validate(net,k,profile,pre)
        save(record,stats)
        freeze(name.with_suffix('.sha256'),[F/'inputs.sha256',record])
    check(name.with_suffix('.sha256'))
    stats=jread(record)
    net.reset(pre if stats['use_prefix'] else None)
    result=run(ROOT/k,net,chunk=250)
    assert len(result)==profile['rows']
    replay=stats['sample' if stats['use_prefix'] else 'reference']
    for key,ref in replay.items():
        assert {a:b for a,b in result[key].items() if a!='key'}==ref,(k,key)
    freeze(F/(name.name+'-outputs.sha256'),[name.with_suffix('.sha256'),ROOT/k/'answers.sha256'])


if __name__=='__main__':
    if 'plan' in sys.argv:
        manifest()
    else:
        check(F/'inputs.sha256')
        with Fixed() as model:
            for suite in sys.argv[1:]:
                for job in BATCHES[suite]:
                    execute(model,job)
