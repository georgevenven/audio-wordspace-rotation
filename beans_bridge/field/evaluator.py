"""Run the published evaluator including its outer post-processor, excluding only other tasks' dependencies."""
from base import *
from typing import Iterable
import ast,math
from functools import lru_cache


@lru_cache(maxsize=1)
def evaluator():
    import torch,logging
    import pandas as pd
    assert hashfile(VENDOR/'config.py')=='02637274b52cd6c01893073483e3c34e66a2b7b8b9b6dbacd516186be168d2a6'
    assert hashfile(VENDOR/'post_processor.py')=='58263e7816a656d5d70ddf3b8d8f370766718e0e7c76b614464f2d2154ca12f1'
    assert (VENDOR/'__init__.py').read_bytes()==b''
    sys.path[:0]=[str(VENDOR.parent),str(ROOT/'cache/zero/eval-libs')]
    from beans_zero.config import beans_cfg,eval_cfg
    from beans_zero.post_processor import EvalPostProcessor
    expected={'evaluate.py':'3de190357ceaa109f5beaed43bb9ae11d3b08bd13c5ffcdd5944750ef4e2cdac',
              'metrics.py':'c4e934fadf8fdb7a27f8234e459374875f3192cac2a8f75236eab9eed30c47bf'}
    need=['AveragePrecision','BinaryF1Score','MulticlassBinaryF1Score','MeanAveragePrecision',
          '_parse_detection_output','_evaluate_detection','evaluate','compute_metrics']
    stages=[]
    for filename in ['metrics.py','evaluate.py']:
        file=VENDOR/filename
        assert hashfile(file)==expected[filename]
        stages.extend(node for node in ast.parse(file.read_text()).body
                      if isinstance(node,(ast.ClassDef,ast.FunctionDef)) and node.name in need)
    assert [s.name for s in stages]==need
    logger=logging.getLogger('detector-verify')
    logger.setLevel(logging.ERROR)
    env=dict(torch=torch,np=np,math=math,Iterable=Iterable,pd=pd,logger=logger,beans_cfg=beans_cfg,eval_cfg=eval_cfg,
        EvalPostProcessor=EvalPostProcessor)
    exec(compile(ast.Module(body=stages,type_ignores=[]),'public-evaluation','exec'),env)
    return env


def outcome(name,a):
    return ', '.join(v for v,p in zip(LABELS[name],a,strict=True) if p and v!='None') or 'None'


def table(name,labels):
    names=LABELS[name]
    index={s:i for i,s in enumerate(names)}
    parse=evaluator()['_parse_detection_output']
    def bits(raw):
        assert isinstance(raw,str),raw
        parts=[x.strip() for x in raw.split(',')]
        assert all(k in names or k=='None' for k in parts),parts
        mask=np.array([name!='None' and name in parts for name in names],int)
        np.testing.assert_array_equal(mask,parse(raw,len(names),index).numpy())
        return mask
    library={r:bits(r) for r in set(labels)}
    return np.stack([library[r] for r in labels])


def per_class(x,y):
    return 2*np.sum(x*y,0)/np.maximum(1,x.sum(0)+y.sum(0))


def verify(name,x,y,raw=None):
    # The outer benchmark call infers its vocabulary from named positives in the full task.
    predicted=[outcome(name,p) for p in x]
    truth=[outcome(name,t) for t in y] if raw is None else raw
    engine=evaluator();task=SETS[name][0]
    frame=engine['pd'].DataFrame(dict(dataset_name=task,prediction=predicted,label=truth))
    score=engine['compute_metrics'](frame)[task]['F1']
    processed=engine['EvalPostProcessor'](set(truth),'detection')(predicted)
    effective=table(name,processed)
    keep=y.any(0)
    assert abs(per_class(effective,y)[keep].mean()-score)<1.e-10
    assert LABELS[name].count('None')==int(name=='gibbon')
    return score,effective


def test():
    for name in LABELS:
        rng=np.random.default_rng(188)
        y=(rng.random((151,len(LABELS[name])))<.1).astype(int)
        if name=='gibbon':y[:,-1]=0
        p=np.roll(y,3,axis=0)
        np.testing.assert_array_equal(table(name,[outcome(name,t) for t in y]),y)
        y[:y.shape[1]]=np.eye(y.shape[1],dtype=int)
        if name=='gibbon':y[:,-1]=0
        values=[verify(name,a,y)[0] for a in [p,y,p*0]]
        print(name,values)
        assert values[1:]==[1.,0.]
        supplied=evaluator()['_evaluate_detection']([outcome(name,t) for t in y],[outcome(name,t) for t in y],LABELS[name])['F1']
        assert supplied==(.75 if name=='gibbon' else 1.)


if __name__=='__main__':test()
