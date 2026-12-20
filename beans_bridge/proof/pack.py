"""Check against the existing evaluation and prepare a model-free scientific replay."""
from replay import FOLDER,BASE,replay
from common import check,freeze,jread,save
from tools import packet
import numpy as np


def prepare():
    check(FOLDER/'export.sha256')
    result=replay()
    source=jread(BASE/'results/accessible.json')
    for g,entry in source.items():
        replayed=result['results'][g]
        assert entry['n']==replayed['n'] and entry['queries']==replayed['queries']
        for mode,name in [('task','correct'),('agreement','agreement')]:
            values=replayed[name]
            for old,new in [('old_average','centered'),('average','span'),('nearest','cosine')]:
                orig=entry[mode]['ensemble'][old]
                assert values['counts'][new]==orig['right']
                if new=='span':continue
                diff=values['span_minus'][new]
                assert diff['gained']==orig['wins'] and diff['lost']==orig['losses']
                np.testing.assert_allclose(diff['query_bootstrap_95_points'],np.array(orig['diff_ci95'])*100.)
    f=FOLDER/'expected.json'
    if f.exists():
        assert jread(f)==result
    else:
        save(f,result)
    freeze(FOLDER/'replay.sha256',[FOLDER/n for n in ('export.sha256','expected.json','replay.py','pack.py','README.md')])
    bundle=packet.collect(['proof/README.md','proof/questions.csv','proof/outputs.csv','proof/format.json',
           'proof/expected.json','proof/replay.py','induction/codes.npz','results/accessible.json',
           'results/reuse.json','docs/induction.md','docs/span.md','docs/reuse.md'])
    bundle['README.md']=b'# Five-vector replay\n\nRun \x60python proof/replay.py\x60. Read [the full guide](proof/README.md) for the assumptions and limitations.\n'
    packet.save('five-vector-replay',bundle)


if __name__=='__main__':
    prepare()
