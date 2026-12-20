"""The official classifier accepts Python int only. Convert NumPy scalar types before its check.
Leave the original scoring source and all blind predictions intact."""
import score
from common import freeze
from pathlib import Path

official=score.accuracy

def native_ints(predictions,truth):
    assert all(int(x)==x for x in [*predictions,*truth])
    return official(list(map(int,predictions)),list(map(int,truth)))

if __name__=='__main__':
    score.accuracy=native_ints
    score.main()
    freeze(score.B/'rescore.sha256',[Path(__file__),score.B/'scores.sha256'])

