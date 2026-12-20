"""Continuous inputs at the exact intervals in the earlier grouping experiment."""
from functools import lru_cache
import json
import sys

import numpy as np
from common import ROOT,H,check,freeze,hashfile,save,jread

sys.path.insert(0,str(ROOT/'syllables'))
from ask_song import bases,saved,dryrun
from extract import F as PILOT,SOURCE,FRAME,COMPLETE
from rotation import FullMap,unit,GAIN,WORDS,mirrors
from stream import Stream
from token_check import Vocabulary
from glimmer import render
from vectors import gguf,MODEL

F=ROOT/'song_groups'
PRIOR=SOURCE/'neighbors'
METHODS=('frames','random','duration','mean','swapped','events','event_random','reduced','translated','neighbors')
LIMIT=896
LEAD=('Assign acoustic types to the automatically detected sounds from one recording. '
      'Each row is one sound, numbered from 1 in time order. ')
LONG=('The ID is followed by a sequence of continuous acoustic vectors, one for each 5 ms frame. '
      'Compare the trajectories of the vectors to recognize recurring sounds. '
      'One sound can contain a changing sequence of directions. ')
SHORT=('The ID is followed by a single continuous acoustic vector summarizing that sound. ')
END=('Similar directions indicate similar sounds. Treat apparent words inside the vectors as '
     'arbitrary sounds with no written meaning. Use one uppercase letter per type. '
     'Give repeats the same letter whether adjacent or far apart. '
     'Use repeated sequences and acoustic similarity to identify types. '
     'Avoid splitting a coherent cluster unless the evidence supports it.\n')
REQUEST=('Give one line per sound, in order, with the numeric ID then one space then its letter. '
         'Include every ID exactly once.\n')


def interval_prompt(lengths,sequence):
    header=LEAD+(LONG if sequence else SHORT)+END
    text='\n'.join(str(i+1)+' @'*int(count) for i,count in enumerate(lengths))
    return render(header+text+'\n'+REQUEST)


def event_vectors(means,words):
    """An event-specific control. Fit only an orthogonal placement to unlabelled sound averages."""
    n=len(means)
    m=means.astype(float)
    m-=m.mean(0)
    directions=unit(m)
    i=int(np.argmax(directions@directions.mean(0)))
    nearest=np.full(n,-1.)
    take=[]
    for _ in range(min(len(words),n)):
        take.append(i)
        nearest=np.maximum(nearest,directions@directions[i])
        nearest[take]=2.
        i=int(np.argmin(nearest))
    assert len(set(take))==min(len(words),n)
    ws=words[:len(take)].astype(float)
    transform=FullMap(m[take],ws,center=True)
    # Align the relative directions of the anchors. Translate every sound by the same event centroid.
    radius=GAIN/float(np.median(np.linalg.norm(m,axis=1)))
    base=transform.pad(m)
    aligned=mirrors(base,transform.mirrors)
    reduced=unit(m@transform.acoustic_axes.T)@transform.native_axes
    center=ws.mean(0)
    translated=center+np.linalg.norm(ws-center,axis=1).mean()*reduced
    np.testing.assert_allclose(np.linalg.norm(np.diff(aligned,axis=0),axis=1),
                               np.linalg.norm(np.diff(m,axis=0),axis=1),rtol=1e-9)
    table=dict(events=radius*aligned,event_random=radius*base,reduced=GAIN*reduced,translated=translated)
    return {k:np.ascontiguousarray(v,dtype='f') for k,v in table.items()},take


def form(c,signals,z,times,words):
    indices=[slice(int(a)//5,int(b)//5) for a,b in times]
    n=len(indices)
    fx=[signals['full'][j] for j in indices]
    length=np.array(list(map(len,fx)))
    full=np.concatenate(fx)
    random=np.concatenate([signals['random'][j] for j in indices])
    duration=np.broadcast_to(GAIN*unit(full.astype(float).mean(0)),full.shape).astype('f')
    mean=np.stack([x.astype(float).mean(0) for x in fx]).astype('f')
    permutation=np.random.default_rng(int(H('note-shuffle/'+c)[:16],16)).permutation(n)
    vectors=dict(frames=full,random=random,duration=duration,mean=mean,swapped=mean[permutation])
    means=np.stack([z[j].mean(0) for j in indices])
    if n>=2:
        delta,take=event_vectors(means,words)
        vectors.update(delta)
    else:
        take=[]
    return vectors,means,dict(lengths=length.tolist(),bounds=np.asarray(times).tolist(),
             permutation=permutation.tolist(),anchors=take)


def prompts(c):
    source=SOURCE/'timing/acoustic'/(c+'.npz')
    prior=np.load(source)
    times=prior['bounds']
    vectors,means,meta=form(c,bases(c),np.load(FRAME)[c],times,np.load(PILOT/'words.npy'))
    ratio=float(np.linalg.norm(means-prior['means'])/np.linalg.norm(prior['means']))
    assert ratio<.0003
    meta.update(support=hashfile(source),relative=ratio)
    earlier=jread(PRIOR/'manifest.json')[c]
    text=(PRIOR/'inputs'/(earlier['trial']+'.txt')).read_text()
    assert len(times)==earlier['count'] and H(text)==earlier['sha256']
    meta['user_text_sha']=H(text)
    long=interval_prompt(meta['lengths'],True)
    short=interval_prompt([1]*len(times),False)
    pairs={k:(long if k in METHODS[:3] else short,x) for k,x in vectors.items()}
    pairs['neighbors']=(render(text),np.empty((0,6656),np.float32))
    assert list(pairs)==list(METHODS)
    return meta,pairs


def plan():
    deps=[PILOT/'geometry.sha256',PILOT/'inputs.sha256',PILOT/'stream.py',
          ROOT/'docs/song-grouping.md',F/'listen.py',F/'grade.py']
    for p in deps[:2]:
        check(p)
    reader=gguf.GGUFReader(str(ROOT/'models'/MODEL))
    tensor=next(x for x in reader.tensors if x.name=='token_embd.weight')
    @lru_cache(None)
    def row(i):
        return gguf.dequantize(tensor.data[i:i+1],tensor.tensor_type)[0]
    turns={}
    details={}
    with Vocabulary() as vocab:
        for c in COMPLETE:
            meta,order=prompts(c)
            details[c]=meta
            for a,(raw,x) in order.items():
                ids=vocab.toks(raw)
                where=np.flatnonzero(ids==vocab.token(' @'))
                assert len(where)==len(x) and len(ids)+LIMIT<4096,(c,a,len(ids))
                slots=np.stack([row(int(i)) for i in ids])
                slots[where]=x
                turns[c+'/'+a]=dict(sha=H(slots.tobytes()),slots=H(x.tobytes()),n=len(ids),text=H(raw))
    assert len(turns)==120 and sum(len(v['bounds']) for v in details.values())==429
    p=F/'design.json'
    obj=dict(clips=details,turns=turns)
    if p.exists():
        assert jread(p)==obj
    else:
        save(p,obj)
    print(len(turns),'prompts, max',max(v['n'] for v in turns.values()),'tokens')
    freeze(F/'inputs.sha256',[*deps,p])


def main():
    check(F/'inputs.sha256')
    plan=jread(F/'design.json')
    turns=plan['turns']
    path=F/'outputs.jsonl'
    previous=saved(path)
    with Stream() as g,path.open('a') as f:
        assert dryrun(g)==jread(PILOT/'decoder-test.json')
        for c in COMPLETE:
            meta,order=prompts(c)
            assert meta==plan['clips'][c]
            for a,(raw,v) in order.items():
                x=g.fill(raw,v)
                receipt=turns.pop(c+'/'+a)
                assert receipt==dict(sha=H(x.tobytes()),slots=H(v.tobytes()),n=len(x),text=H(raw))
                if (c,a) in previous:
                    assert previous.pop((c,a))['sha']==receipt['sha']
                    continue
                out=g.decode(x,LIMIT)
                obj=dict(clip=c,arm=a,**out)
                print(json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False),file=f,flush=True)
                print(120-len(turns),'/',120,c,a,out['generated'],out['ended'],g.report())
    assert not previous and not turns and len(saved(path))==120
    freeze(F/'outputs.sha256',[F/'inputs.sha256',path])


if __name__=='__main__':
    plan() if 'plan' in sys.argv else main()
