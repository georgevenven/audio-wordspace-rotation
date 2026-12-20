"""Restore the original set labels for each permutation before averaging probabilities."""
from questions import *
from choices import answers
from glimmer import soft


def back(s):
    return [CODES.index(sorted((i+s)%3 for i in indices)) for indices in CODES]


def rerank(p):
    assert p.shape==(3,8)
    joint=np.zeros_like(p)
    for s in range(3):joint[s,back(s)]=p[s]
    assert np.allclose(1.,joint.sum(axis=1))
    return CODES[int(joint.sum(0).argmax())]


def test():
    for j in range(8):
        p=np.zeros((3,8))
        for s in range(3):
            p[s,back(s).index(j)]=1.
            assert sorted(back(s))==list(range(8))
        assert rerank(p)==CODES[j]


def t4():
    decisions=jread(AR/'examples-rules.json')
    model=answers(EX)
    for k,out in decisions.items():
        for m in ['joint','acoustic']:
            p=np.stack([soft(model[f'{k}/{s}/{m}']['logits']) for s in range(3)])
            out[m]=rerank(p)
            out[m+'_wrong']=CODES[int(p.sum(0).argmax())]
            out[m+'_first']=CODES[int(p[0].argmax())]
        out['missing']=CODES[LABELS.index(model[f'{k}/0/missing']['top'])]
    assert len(decisions)==200
    return decisions


def old():
    decisions=jread(AR/'names-rules.json')
    model=answers(OPEN)
    assert len(decisions)==18560
    for k,out in decisions.items():
        seen=out.pop('screen')
        out['all_at_screen']=CODES[-1] if seen else []
        for m in ['joint','acoustic']:
            item=f'{k}/{m}'
            assert (item in model)==seen
            out[m]=CODES[LABELS.index(model[item]['top'])] if seen else []
            out['all_at_'+m]=CODES[-1] if out[m] else []
    return decisions


def main():
    test()
    results={'zero':old(),'next':t4()}
    path=AR/'decisions.json'
    if path.exists():assert jread(path)==results
    else:save(path,results,True)
    freeze(AR/'locked.sha256',[path,Path(__file__),AR/'assess.py',EX/'answers.sha256',OPEN/'answers.sha256',
        EX/'inputs.sha256',OPEN/'inputs.sha256',ROOT/'results/detection.py',FIELD/'evaluator.py',FIELD/'grade.py'])
    print('Locked',[(s,len(r)) for s,r in results.items()])


if __name__=='__main__':main()
