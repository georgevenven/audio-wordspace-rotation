"""One fresh, ordinary user turn per clip and condition. No boundary labels or signal summaries."""
import json
import sys
from functools import lru_cache

import numpy as np

from common import ROOT,H,check,save,jread,freeze
from extract import F,COMPLETE
from rotation import CACHE,at,load,CONTROLS,WORDS
from stream import Stream
from glimmer import render
from token_check import Vocabulary
from vectors import gguf,MODEL

LIMIT=1152
START = ('Annotate one five-second birdsong recording. You are receiving a continuous sequence of '
         '1000 acoustic vectors in chronological order. One vector is one 5 ms frame. '
         'Similar directions indicate similar sounds. Treat any apparent words inside the sequence '
         'as arbitrary sounds with no written meaning. '
         'Identify the recurring syllables, their boundaries, silent gaps, and any repeated motif. '
         'A syllable can change substantially inside its boundaries. Use repeated trajectories and '
         'quiet stretches to tell changes within a syllable from the start of a new one. ')
END = ('End of recording. Give a chronological list of nonoverlapping vocal syllables. '
       'For each syllable, write exactly one line containing the integer start frame, integer end frame, '
       'and one uppercase letter for its acoustic type, separated by spaces. '
       'Count from 0 to 1000. Include the start and exclude the end. Leave silence as gaps. '
       'Assign types yourself, reusing the same letter for acoustically similar syllables. '
       'Finish with MOTIF followed by a space and a sequence of your letters that occurs at least twice, '
       'or MOTIF NONE. Return only the rows and that last line.')


def prompt(bare):
    if bare:
        body='The frame stream starts at 0 and runs through 999.\n'+' @'*1000
    else:
        body=('Each line begins with its first frame index, followed by exactly 20 frames. '
              'Line breaks mark the clock only. A syllable can cross them.\n')
        body+='\n'.join(str(t)+' @'*20 for t in range(0,1000,20))
    return render(START+body+'\n'+END)


def cases():
    for species in 'ZBC':
        order=[c for c in COMPLETE if c.startswith(species)]
        for arm in CONTROLS:
            for c in order:
                yield c,arm


@lru_cache(maxsize=4)
def bases(c):
    return load(c)


def inspect():
    deps = [F/'geometry.sha256',F/'stream.cpp',F/'stream.py',F/'compile.sh',F/'ask_song.py',
            ROOT/'tools/read.cpp',ROOT/'bridge/vectors.py',ROOT/'bridge/token_check.py',
            ROOT/'bridge/glimmer.py',ROOT/'sources/chat_template.jinja']
    check(deps[0])
    layouts={}
    table = gguf.GGUFReader(str(ROOT/'models'/MODEL))
    tok = next(t for t in table.tensors if t.name=='token_embd.weight')
    @lru_cache(None)
    def row(i):
        return gguf.dequantize(tok.data[i:i+1],tok.tensor_type)[0]
    with Vocabulary() as v:
        for bare in (True,False):
            raw=prompt(bare)
            ids=v.toks(raw)
            where=np.flatnonzero(ids==v.token(' @'))
            assert len(where)==1000 and len(ids)+LIMIT<4096
            assert all((' '+word+' ') not in raw for word in WORDS)
            if bare:
                assert np.all(np.diff(where)==1)
            else:
                assert np.all(np.diff(where.reshape(50,20),axis=1)==1)
            layouts[bare] = (np.stack([row(int(i)) for i in ids]),where)
            print('Bare' if bare else 'Timed',len(ids),'tokens in, max',LIMIT,'out')
    article=jread(F/'rotations.json')
    turns={}
    for c,arm in cases():
        bare=arm=='bare'
        template,spots=layouts[bare]
        x=at(bases(c),arm,c)
        assert H(x.tobytes())==article[c]['slots'][arm]
        t=template.copy()
        t[spots]=x
        turns[c+'/'+arm]=dict(prompt_sha=H(prompt(bare)),sha=H(t.tobytes()),n=len(t),
                 slots=H(x.tobytes()),frame_count=len(spots))
    assert len({a['sha'] for a in turns.values()})==len(turns)==84
    p=F/'turns.json'
    if p.exists():
        assert jread(p)==turns
    else:
        save(p,turns)
    freeze(F/'inputs.sha256',[p,*deps])
    print('Verified',len(turns),'complete input hashes, with no shared answers.')


def saved(path):
    out={}
    if path.exists():
        for r in map(json.loads,path.open()):
            key=(r['clip'],r['arm'])
            assert key not in out
            out[key]=r
    return out


def dryrun(model):
    text = render('Write only the word orange in lowercase with no punctuation.')
    ids = model.toks(text)
    x=model.embed(ids)
    sample=model.decode(x,20)
    replay=model.decode(x,20)
    assert replay==sample and sample['ended'] and sample['answer'].strip().lower()=='orange',sample
    expected=sample['tokens']
    for i,token in enumerate(expected):
        assert int(model.forward(model.embed([*ids,*expected[:i]])).argmax())==token
    return sample


def main():
    check(F/'inputs.sha256')
    turns=jread(F/'turns.json')
    path=F/'outputs.jsonl'
    previous=saved(path)
    complete=[]
    with Stream() as g,path.open('a') as file:
        p=F/'decoder-test.json'
        audit=dryrun(g)
        if p.exists():
            assert jread(p)==audit
        else:
            save(p,audit)
        for i,(c,arm) in enumerate(cases(),1):
            raw=prompt(arm=='bare')
            orig=turns.pop(c+'/'+arm)
            v=at(bases(c),arm,c)
            x=g.fill(raw,v)
            assert orig==dict(prompt_sha=H(raw),sha=H(x.tobytes()),n=len(x),
                              slots=H(v.tobytes()),frame_count=len(v))
            complete.append((c,arm))
            if (c,arm) in previous:
                r=previous.pop((c,arm))
                assert r['sha']==orig['sha'] and r['slot_sha']==orig['slots']
                continue
            result=g.decode(x,LIMIT)
            r=dict(clip=c,arm=arm,slot_sha=orig['slots'],**result)
            print(json.dumps(r,ensure_ascii=False,separators=(',',':'),allow_nan=False),file=file,flush=True)
            print(i,'/',84,c,arm,result['generated'],'end',result['ended'],g.report())
            if i%28==0:
                done={a:b for a,b in saved(path).items() if a[0][0]==c[0]}
                assert len(done)==28
                file_part=F/(c[0]+'-outputs.json')
                if file_part.exists():
                    assert list(done.values())==jread(file_part)
                else:
                    save(file_part,list(done.values()),True)
                freeze(F/(c[0]+'-outputs.sha256'),[F/'inputs.sha256',file_part])
    assert not previous and not turns and list(saved(path))==complete
    freeze(F/'outputs.sha256',[F/'inputs.sha256',p,path,*[F/(c+'-outputs.sha256') for c in 'ZBC']])


if __name__=='__main__':
    inspect() if 'plan' in sys.argv else main()
