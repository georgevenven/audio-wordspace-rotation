"""No clock tokens in any arm. Compact, exact lower triangles of the four mean head matrices."""
import sys

import numpy as np

from common import ROOT,H,hashfile,jread,check,save,freeze
from questions import F,PILOT,CACHE,SLOTS,dataset,prompt,shuffle,saved
sys.path.insert(0,str(ROOT/'song_attention'))
from observe import Observer,sites,read_channels,F as PROBE

LOCATION=CACHE/'attention'
MODES=('full','random','permuted')
LOWER=np.tril_indices(1000)


def placement(c,source,m):
    arm='random' if m=='random' else 'full'
    signals=np.load(SLOTS/(c+'.npz'))[arm]
    assert H(signals.tobytes())==source[c]['signals'][arm]
    if m=='permuted':
        signals=signals[shuffle(c)]
    return signals


def observe():
    for p in [F/'prompts.sha256',F/'grade-plan.sha256',PROBE/'plan.sha256',F/'replies.sha256']:
        check(p)
    LOCATION.mkdir(exist_ok=True,parents=True)
    locations,groups=sites()
    prior=saved(F/'replies.jsonl')
    source=jread(F/'representations.json')
    plans=jread(F/'prompts.json')
    raw=prompt(True)
    output=F/'attention.json'
    done=jread(output) if output.exists() else {}
    with Observer() as g:
        pos=g.arrangement(raw)[1]
        assert len(pos)==1000 and np.all(np.diff(pos)==1)
        for c in dataset():
            for m in MODES:
                key=c+'-'+m
                path=LOCATION/(key+'.npy')
                if key in done:
                    assert hashfile(path)==done[key]['sha']
                    continue
                v=placement(c,source,m)
                x=g.fill(raw,v)
                info=dict(input_sha=H(x.tobytes()),slots=H(v.tobytes()))
                assert plans[c]['bare']['text']==H(raw)
                score,observations=g.observe(x,locations)
                info['first']=int(score.argmax())
                info['prob']=float(1/np.exp(score.astype(float)-score.max()).sum())
                if m=='full':
                    old=prior[c,'bare']
                    assert info['input_sha']==old['sha']==plans[c]['bare']['sha']
                    assert info['first']==old['tokens'][0]
                    info['error']=abs(info['prob']-old['first_probability'])
                    assert info['error']<.005
                elif m=='permuted':
                    assert info['slots']==plans[c]['permuted']['slots']
                result,diagnostic=read_channels(observations,pos,groups)
                a,b=LOWER
                values=np.ascontiguousarray(result['weights'][:,a,b])
                assert values.dtype==np.float32 and values.shape==(4,500500)
                with path.with_suffix('.partial').open('wb') as handle:
                    np.save(handle,values)
                path.with_suffix('.partial').replace(path)
                np.testing.assert_array_equal(values,np.load(path))
                done[key]=dict(**info,sha=hashfile(path),worst=diagnostic['max_relative'])
                save(output,done)
                del result,observations
                print(len(done),'/',270,key,round(diagnostic['max_relative'],6),g.report())
    assert len(done)==270
    freeze(F/'attention.sha256',[F/'grade-plan.sha256',F/'replies.sha256',PROBE/'plan.sha256',output])


if __name__=='__main__':
    observe()
