"""A uniform word-copy or translation prompt on every time step, with one two-pole reflection."""
from functools import lru_cache
import sys

import numpy as np
from scipy.fft import idct

from common import ROOT,H,jread,save,check,hashfile,freeze
from acoustics import PILOT,CACHE,F,COMPLETE,FRAME,all_poles,unit
from read_frames import Listener
from rotation import FullMap,GAIN,mirrors,samples
from token_check import Vocabulary
from glimmer import render
from vectors import gguf,MODEL

GUIDE=('frequent','null')
FORMS=('copy','swap','control','native','semantic','rule','reverse')
WORDS=(' salt',' lake',' rest',' song',' A',' B')


def prompt(form):
    if form in ('rule','reverse'):
        a,b=('A','B') if form=='rule' else ('B','A')
        request=('On each line translate the word before the word equals to its letter. '
                 f'Write {a} for salt and {b} for lake. Use only a single uppercase letter. ')
    else:
        a,b=('rest','song') if form=='semantic' else ('salt','lake')
        request=('On each line repeat the word just before the word equals, exactly once. '
                 f'The word is either {a} or {b}. Do not explain. ')
    return render(request+'Keep every row independent.\n'+' @ equals\n'*1000)


def vocabulary():
    reader=gguf.GGUFReader(str(ROOT/'models'/MODEL))
    matrix=next(v for v in reader.tensors if v.name=='token_embd.weight')
    @lru_cache(None)
    def token(i):
        return gguf.dequantize(matrix.data[i:i+1],matrix.tensor_type)[0]
    with Vocabulary() as tok:
        table=np.array([tok.token(w) for w in WORDS],np.int32)
        sites={}
        for form in FORMS:
            ids=tok.toks(prompt(form))
            pos=np.flatnonzero(ids==tok.token(' @'))
            assert len(ids)<4096 and len(pos)==1000 and np.all(ids[pos+1]==tok.token(' equals'))
            sites[form]=(np.stack([token(int(i)) for i in ids]),pos)
    words=np.stack([token(int(i)) for i in table])
    return table,words.astype(float),sites


def reflect(x,direction,target):
    axis=unit(direction-target)
    x=x-2*(x@axis)[:,None]*axis
    np.testing.assert_allclose(direction-2*(direction@axis)*axis,target,atol=1.e-10)
    return x,axis


def analysis(z,background,words,checks=True):
    basis=np.load(PILOT/'words.npy')
    rotation=FullMap(z[samples(z)],basis,center=True)
    raw=z.astype(float)
    for name,(origin,pole) in all_poles(raw,background):
        if name not in GUIDE:
            continue
        values=raw-origin
        u=mirrors(rotation.pad(pole[None,:]),rotation.mirrors)[0]
        native=mirrors(rotation.pad(values),rotation.mirrors)
        scale=GAIN/float(np.median(np.linalg.norm(values,axis=1)))
        plain=scale*native
        aim=unit(words[1]-words[0])
        oriented,axis=reflect(plain,u,aim)
        values_placed=oriented.astype('f')
        direction=values@pole
        if checks:
            np.testing.assert_allclose(direction,(values_placed@aim)/scale,atol=2.e-6,rtol=1e-6)
            reverse=values_placed.astype(float)/scale
            reverse-=2*(reverse@axis)[:,None]*axis
            back=mirrors(reverse,rotation.mirrors[::-1])
            decoded=idct(back,axis=1,norm='ortho')[:,rotation.where]*rotation.sign+origin
            assert np.max(np.abs(raw-decoded))<1e-5
        for form in FORMS:
            if form in ('copy','rule','reverse'):
                x=values_placed
            elif form=='control':
                x=plain.astype('f')
            elif form=='native':
                radius=np.linalg.norm(words[1]-words[0])*.5
                distance=np.mean(np.sort(direction)[-200:])
                x=(words[:2].mean(0)+oriented*(radius/(scale*distance))).astype('f')
            elif form=='swap':
                x=reflect(plain,u,-aim)[0].astype('f')
            elif form=='semantic':
                x=reflect(plain,u,unit(words[3]-words[2]))[0].astype('f')
            else:
                raise ValueError(form)
            yield name,form,x,direction


def inputs(c,words,sites):
    z=np.load(FRAME)[c]
    blank=np.load(CACHE/(c+'-blank.npy'))
    assert H(blank.tobytes())==jread(F/'nulls.json')[c]
    for space,form,v,d in analysis(z,blank,words):
        template,pos=sites[form]
        x=template.copy()
        x[pos]=v
        meta=dict(slots=H(v.tobytes()),sha=H(x.tobytes()),rule=H(prompt(form)),tokens=len(x),
                  reference=H(d.tobytes()))
        yield c+'/'+space+'/'+form,meta,x,pos+1,d


def plan():
    deps=[PILOT/'geometry.sha256',F/'initial.sha256',ROOT/'song_states/inputs.sha256',
          F/'slots.py',F/'judge.py',ROOT/'docs/song-gate.md']
    for p in deps[:3]:
        check(p)
    table,words,sites=vocabulary()
    plans={}
    for c in COMPLETE:
        for k,v,*_ in inputs(c,words,sites):
            plans[k]=v
        for g in GUIDE:
            rows=[plans[c+'/'+g+'/'+m] for m in FORMS]
            assert len({r['slots'] for r in rows})==5 and len({r['sha'] for r in rows})==len(FORMS)
        print(c,len(plans))
    p=F/'inputs.json'
    data=dict(words=WORDS,ids=table.tolist(),trials=plans)
    if p.exists():
        assert jread(p)==dict(data,words=list(WORDS))
    else:
        save(p,data)
    freeze(F/'inputs.sha256',[p,*deps])


def verify(g,x,pos,table,logits,top):
    deltas=[]
    for j in [0,413,999]:
        out=g.forward(x[:pos[j]+1]).copy()
        gap=float(np.max(np.abs(logits[j]-out[table])))
        deltas.append(dict(gap=gap,same=bool(top[j]==out.argmax())))
    assert max(t['gap'] for t in deltas)<.25
    return deltas


def run():
    check(F/'inputs.sha256')
    table,words,sites=vocabulary()
    plan=jread(F/'inputs.json')
    assert table.tolist()==plan['ids']
    p=F/'observations.json'
    observations=jread(p) if p.exists() else {}
    with Listener() as g:
        for c in COMPLETE:
            for k,meta,x,pos,d in inputs(c,words,sites):
                path=CACHE/(k.replace('/','_')+'.npz')
                assert plan['trials'].pop(k)==meta
                if k in observations:
                    assert observations[k]['stored']==hashfile(path)
                    continue
                v,top,final=g.series(x,pos,table)
                tests=verify(g,x,pos,table,v,top) if c=='Z1' else []
                with path.with_suffix('.partial').open('wb') as f:
                    np.savez(f,logits=v,top=top,coordinate=d)
                path.with_suffix('.partial').replace(path)
                observations[k]=dict(stored=hashfile(path),checks=tests)
                save(p,observations)
                print(k,len(observations),'/',len(observations)+len(plan['trials']),g.report())
    assert not plan['trials'] and len(observations)==168
    freeze(F/'observed.sha256',[F/'inputs.sha256',p])


if __name__=='__main__':
    plan() if 'plan' in sys.argv else run()
