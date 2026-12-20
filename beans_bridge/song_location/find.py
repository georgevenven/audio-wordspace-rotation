"""Ask for an address in a 1,000-frame stream. No classes or event proposals are needed."""
import json
import sys
from functools import lru_cache
import numpy as np

from common import ROOT,H,check,save,jread,freeze,hashfile
from encode import clips,layout,reference,F,PILOT,CACHE,WIDTH,K,LETTERS
from glimmer import render
from stream import Stream,gguf,MODEL
from ask_song import dryrun
from token_check import Vocabulary

ARMS=('exact','shifted','random','shifted_random','broken','independent','moved','relabeled','reverse','before')
LIMIT=12
COUNT=102*4*len(ARMS)


@lru_cache(None)
def question(order,before):
    side='before' if before else 'after'
    pre=('Locate a short excerpt in one five-second recording of bird sounds. '
         'Each of the four parts contains 250 continuous acoustic vectors. '
         f'The capital letter {side} each part is its address. '
         'The excerpt is 50 consecutive vectors from one part. '
         'It can be a close match. Compare the sequences of sounds. Ignore written meanings.\n')
    text=' @'*K
    lines=[k+text if before else text+' '+k for k in order]
    tail=('\nExcerpt:'+' @'*WIDTH+'\nWhich part contains that excerpt? '
          'Reply with the single address letter A, B, C, or D and nothing else.')
    return render(pre+'\n'.join(lines)+tail)


def views(c,entries):
    x,_=reference(c)
    p=CACHE/(c+'.npz')
    assert hashfile(p)==entries[c]['file']
    with np.load(p) as data:
        shifted={k:data[k].reshape(4,WIDTH,-1) for k in data.files}
    starts,letters=layout(c)
    assert starts==entries[c]['starts'] and letters==entries[c]['keys']
    order=''.join(letters)
    base={k:np.stack([x[k][i:i+WIDTH] for i in starts]) for k in ('full','random')}
    for arm in ARMS:
        location='random' if arm in ('random','shifted_random') else 'full'
        source=x[location]
        query=shifted[location] if arm in ('shifted','shifted_random') else base[location]
        codes=order
        if arm=='broken':
            query=base['random']
        if arm=='independent':
            rng=np.random.default_rng(472901)
            x0=query
            query=query[:,:,rng.permutation(x0.shape[-1])]*rng.choice([-1.,1.],x0.shape[-1]).astype('f')
            v=x0.reshape(-1,x0.shape[-1]).astype(float)
            w=query.reshape(-1,x0.shape[-1]).astype(float)
            np.testing.assert_allclose(v@v.T,w@w.T,rtol=1.e-9,atol=1.e-9)
        if arm=='moved':
            source=np.roll(source,K,axis=0)
        if arm=='relabeled':
            codes=''.join(LETTERS[(LETTERS.index(v)+1)%4] for v in order)
        if arm=='reverse':
            query=query[:,::-1].copy()
        raw=question(codes,arm=='before')
        yield arm,raw,codes,source,query


def unit(x):
    x=x.astype(np.float32,copy=False)
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-12)


def acoustic(source,queries):
    # This comparison never enters the prompt.
    base=source.reshape(4,K,-1)
    z=unit(base)
    mean=unit(queries.mean(1))@unit(base.mean(1)).T
    windows=[]
    for query in unit(queries):
        grid=z@query.T
        pieces=np.stack([grid[:,j:K-WIDTH+j+1,j] for j in range(WIDTH)])
        windows.append(pieces.mean(0).max(1))
    return np.array(windows),mean


def design():
    deps=[F/'shifted.sha256',PILOT/'outputs.sha256',F/'find.py',F/'judge.py',
          ROOT/'docs/song-location-control.md',ROOT/'new_songs/summaries.py']
    for p in deps[:2]:
        check(p)
    gg=gguf.GGUFReader(str(ROOT/'models'/MODEL))
    native=next(v for v in gg.tensors if v.name=='token_embd.weight')
    @lru_cache(None)
    def row(i):
        return gguf.dequantize(native.data[i:i+1],native.tensor_type)[0]
    entries=jread(F/'shifted.json')
    plans={}
    with Vocabulary() as v:
        ids=[v.token(k) for k in LETTERS]
        @lru_cache(maxsize=3)
        def xtext(raw):
            seq=v.toks(raw)
            q=np.flatnonzero(seq==v.token(' @'))
            assert len(seq)+LIMIT<2048 and len(q)==1050
            for i in range(0,1000,K):
                assert np.all(np.diff(q[i:i+K])==1)
            assert np.all(np.diff(q[-50:])==1)
            return np.stack([row(int(j)) for j in seq]),q
        for c in clips():
            trial={}
            cache={}
            for arm,raw,codes,source,queries in views(c,entries):
                base,loc=xtext(raw)
                template=base.copy()
                template[loc[:-WIDTH]]=source
                song=H(source.tobytes())
                key=(song,H(queries.tobytes()))
                if key not in cache:
                    cache[key]=acoustic(source,queries)
                aligned,avg=cache[key]
                for j,q in enumerate(queries):
                    x=template.copy()
                    x[loc[-WIDTH:]]=q
                    trial[arm+'-'+str(j)]=dict(sha=H(x.tobytes()),source=song,query=H(q.tobytes()),tokens=len(x),
                           prompt=H(raw),address=codes,scan=aligned[j].tolist(),average=avg[j].tolist())
            for j in range(4):
                def read(tag):
                    return trial[tag+'-'+str(j)]
                a=read('exact')
                b=read('shifted')
                assert a['sha']!=b['sha'] and a['query']!=b['query']
                assert a['source']==b['source']==read('broken')['source']==read('reverse')['source']
                assert a['query']==read('relabeled')['query']==read('moved')['query']==read('before')['query']
                assert a['source']==read('relabeled')['source']
                assert a['prompt']==read('moved')['prompt']==b['prompt']
                assert np.argmax(a['scan'])==j and a['scan'][j]>.99999
                for k in ('scan','average'):
                    np.testing.assert_allclose(a[k],read('random')[k],atol=4.e-6,rtol=0)
                    np.testing.assert_allclose(b[k],read('shifted_random')[k],atol=4.e-6,rtol=0)
                    np.testing.assert_allclose(np.roll(a[k],1),read('moved')[k],atol=4.e-6,rtol=0)
            assert len(trial)==len({item['sha'] for item in trial.values()})==len(ARMS)*4
            plans[c]=trial
            print(c,len(plans),'/',102,len(plans)*4*len(ARMS))
    p=F/'plan.json'
    save(p,dict(letters=ids,turns=plans),True)
    freeze(F/'plan.sha256',[*deps,p])


class Reader(Stream):
    def forward(self,x):
        logits=super().forward(x)
        self.scores=logits[self.letter_ids].copy()
        return logits


def prior():
    p=F/'turns.jsonl'
    observed={}
    if p.exists():
        for item in map(json.loads,p.open()):
            k=(item['clip'],item['id'])
            assert k not in observed and item['generated']==len(item['tokens'])
            observed[k]=item
    return observed


def run():
    check(F/'plan.sha256')
    data=jread(F/'plan.json')
    planned=data['turns']
    entries=jread(F/'shifted.json')
    done=prior()
    p=F/'turns.jsonl'
    n=0
    with Reader() as g,p.open('a',buffering=1) as sink:
        g.letter_ids=[g.token(k) for k in LETTERS]
        assert data['letters']==g.letter_ids
        assert dryrun(g)==jread(PILOT/'decoder-test.json')
        for c in clips():
            expected=planned.pop(c)
            for arm,raw,_,source,queries in views(c,entries):
                for j,q in enumerate(queries):
                    n+=1
                    tag=arm+'-'+str(j)
                    check_row=expected.pop(tag)
                    if (c,tag) in done:
                        assert done.pop((c,tag))['sha']==check_row['sha']
                        continue
                    x=g.fill(raw,np.concatenate([source,q]))
                    assert H(x.tobytes())==check_row['sha']
                    r=g.decode(x,LIMIT)
                    assert r['sha']==check_row['sha']
                    scores=g.scores.tolist()
                    if r['tokens'][0] in g.letter_ids:
                        assert r['tokens'][0]==g.letter_ids[np.argmax(scores)]
                    row=dict(clip=c,id=tag,letters=scores,**r)
                    print(json.dumps(row,separators=(',',':'),allow_nan=False),file=sink)
                    if n%20==0 or n==COUNT:
                        print(n,'/',COUNT,g.report())
            assert not expected
    assert len(prior())==n==COUNT and not planned and not done
    freeze(F/'turns.sha256',[F/'plan.sha256',p])


if __name__=='__main__':
    design() if 'plan' in sys.argv else run()
