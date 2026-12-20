"""Small synthetic tests for the bridges, blind lexicons and published per-task scorer."""
from assemble import *
from pathlib import Path
from tempfile import TemporaryDirectory
from survey import grade


def names_test():
    for level in LEVELS:
        axes=lineage(level)
        q=vocabulary(f'unseen-{level}-cmn')
        z=np.tile(np.eye(len(axes),len(q)),(2,1,1))
        maps={level:dict(sources=sci_names(level),options=q,logits=z)}
        first=sci_names(level)[0]
        candidates0=candidates(level,True)
        assert set(candidates0).isdisjoint(axes)
        assert all(n not in blocked(level) and parentage(n)[2] for n in candidates0)
        neighbours=tuple(candidates0[:3])
        raw={'a':dict(proxies=neighbours,top_neighbor=neighbours[0],source=first,
            open={'open_perch':first},closed={k:first for k in ('perch','peak','main','birdnet')})}
        for mode in ('sci','cmn','tax'):
            d=as_names(raw,level,mode,maps,{neighbours:first},first)['a']
            assert d['inventory']==d['masked_lm']==d['masked_prior']
            assert d['inventory'] in vocabulary('unseen-'+level+'-'+mode)
            if mode!='cmn':assert d['incorrect_binding']!=d['inventory']
        print('Verified',level,'exclusions and name bindings')


def fake_outputs(t):
    opts=vocabulary(t)
    if SETTINGS[t]['task']=='detection':opts=[n for n in opts if n!='None']+['None']
    y=[opts[(i*17)%len(opts)] for i in range(16)]
    cols=[*COLUMNS[t]]
    if t in SCIENTIFIC:cols+=['masked_lm','masked_hierarchy']
    d={str(i):{m:y[i] for m in cols} for i in range(16)}
    rows={k:dict(audio=H(k+' fake'),key=k) for k in d}
    negative(d,rows,cols)
    return rows,d,dict(zip(d,y))


def score_test():
    # Redirect every CSV and all input metadata into a temporary, synthetic release.
    prev=grade.A
    try:
        with TemporaryDirectory() as folder:
            grade.A=Path(folder)
            tables={}
            for t in SCOPE:
                rs,p,y=fake_outputs(t)
                save(grade.A/(t+'.json'),rs)
                tables[t]=table=grade.evaluate_task(t,p,y)
                scores=table['results']
                for field in COLUMNS[t]:
                    assert scores[field]['official']==1.
                    assert scores[field]['ci95'][1]==1.
            report=grade.overlap(tables)
            assert all(z['shared']==16 and z['union']==16 for z in report.values())
    finally:
        grade.A=prev


if __name__=='__main__':
    names_test()
    score_test()
