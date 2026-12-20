"""Matched chat turns in random, word-oriented and disrupted coordinates."""
import sys
import numpy as np
from common import ROOT, H, jread, check, save, freeze

sys.path[:0] = [str(ROOT / 'letters'), str(ROOT / 'words')]
from transfer import Listener, assign, existing, write, many, replica, check_text
from layout import input_cases, unit

F = ROOT / 'direct'
SIZES = {'beans':1280, 'species':3138, 'esc':3200}
STUDIES = tuple(SIZES)


def animals():
    old = existing(ROOT/'orient/beans.jsonl')
    anchors = replica.vocab()[:4]
    previous = existing(ROOT/'question/outputs.jsonl')
    songs = ((g,k,x) for g,k,name,x in replica.items('beans') if name=='song')
    for ((g,k),order,frames,_), (s,t,x) in zip(input_cases(),songs,strict=True):
        assert (s,t) == (g,k)
        for name in ('shift','rigid_other','subspace'):
            assert H(frames[name].tobytes()) == old[g,k,name]['slot_sha']
        pool = dict(rigid=frames['rigid'], random=frames['span'], spun=frames['subspace'],
                    other=frames['rigid_other'], shift=frames['shift'], broken=frames['broken'])
        views = dict(replica.slots(replica.transform(x),anchors))
        song = dict(rigid=views['rigid'], random=views['projected'])
        # Use the broken query from the original question, a rotation *within* the word space.
        song['broken'] = frames_for_song(views['rigid'], x, anchors)
        for group,slots in [('pooled',pool),('song',song)]:
            fixed = {a:previous[g,k,group,a] for a in slots if (g,k,group,a) in previous}
            assert set(fixed)==({'rigid','random','broken'} if group=='pooled' else {'rigid','broken'})
            yield (group,k),order,slots,fixed,g


def frames_for_song(rigid,x,anchors):
    y = replica.transform(x)['projected']
    frame = replica.Carrier(y[:4], anchors)
    scaled = frame.place(y,broken=True).astype('f')*(5*replica.NATIVE)
    assert np.array_equal(scaled[:4],rigid[:4])
    return scaled


def extra_frames(study):
    if study=='species':
        for k,n,data in many.examples():
            yield (str(n),k),data[0]
    else:
        ref = many.Target(replica.vocab()[:4])
        for g,k,model,x in replica.items('esc'):
            yield (model,k),many.build(x,ref)[0]


def episodes(study):
    if study=='beans':
        yield from animals()
        return
    for (key,n,inputs,order,alt),(copy,views) in zip(assign(study),extra_frames(study),strict=True):
        assert key==copy and len(order)==n
        for tag in ('random','rigid'):
            np.testing.assert_array_equal(inputs[tag],views[tag])
        if study=='species':
            np.testing.assert_array_equal(inputs['broken'],views['broken'])
        yield key,order,{t:views[t] for t in ('rigid','random','spun','broken')},{},study


def verify(order,slots,fixed):
    q = unit(slots['rigid'])
    size = np.linalg.norm(slots['rigid'].astype(float),axis=1)
    largest = 0.
    for tag,x in slots.items():
        assert x.shape==(len(order)+1,6656) and np.isfinite(x).all()
        assert np.allclose(np.linalg.norm(x.astype(float),axis=1),size,atol=2.e-5,rtol=0)
        if tag in fixed:
            verify_hash(fixed[tag],order,x)
        if tag=='broken':
            assert np.array_equal(x[:-1],slots['rigid'][:-1])
            continue
        y = unit(x)
        err = float(np.max(np.abs(y@y.T - q@q.T)))
        assert err<1.e-6
        largest = max(largest,err)
    return dict(order=order,cosine_error=largest,sha={tag:H(x.tobytes()) for tag,x in slots.items()})


def verify_hash(record,order,x):
    assert record['slot_sha']==H(x.tobytes())
    assert record['order']==order and record['style']=='knn'


def plan():
    check_text()
    deps = [ROOT / f for f in ['letters/plan.sha256', 'question/outputs.sha256', 'words/geometry.sha256',
                               'words/layout.py', 'orient/beans.sha256','many/place.py', 'metrics.py']]
    for dep in deps:
        if dep.suffix=='.sha256':
            check(dep)
    table = {}
    for study in STUDIES:
        rows = {}
        for key,order,slots,fixed,name in episodes(study):
            k = '/'.join(key)
            assert k not in rows
            rows[k] = dict(domain=name,**verify(order,slots,fixed))
        assert len(rows)==SIZES[study]
        print(study,len(rows),'largest cosine error',max(v['cosine_error'] for v in rows.values()))
        table[study] = rows
    index = F/'inputs.json'
    if index.exists():
        assert table==jread(index)
    else:
        save(index,table,True)
    freeze(F/'plan.sha256',[*deps,index,F/'ask.py',F/'measure.py',ROOT/'docs/direct.md'])


def validate_cached(g,record,order,x):
    verify_hash(record,order,x)
    base,loc,answers,label = g.blank_input('knn',order)
    prompt = base.copy()
    prompt[loc] = x
    assert record['vector_sha']==H(prompt.tobytes()) and record['prompt']==label
    assert record['choices']==answers
    return prompt


def finish(g,row,order,x):
    p = validate_cached(g,row,order,x)
    if row['prediction']>=0 and 'next_token' not in row:
        v = int(g.forward(np.vstack([p,g.row(row['top'])])).argmax())
        row = dict(row,next_token=v,stopped=bool(g.lib.is_end(v)),next_piece=g.piece(v).decode(errors='replace'))
    return row


def run(study):
    check(F/'plan.sha256')
    source = ROOT/('question/outputs.sha256' if study=='beans' else 'letters/'+study+'.sha256')
    check(source)
    old = {} if study=='beans' else existing(ROOT/'letters'/f'{study}.jsonl')
    path = F/f'{study}.jsonl'
    done = existing(path)
    plan = jread(F/'inputs.json')[study]
    seen = []
    with Listener() as g,path.open('a') as out:
        for i,(key,order,slots,fixed,name) in enumerate(episodes(study),1):
            seen.append(key)
            assert plan.pop('/'.join(key))==dict(domain=name,**verify(order,slots,fixed))
            if study!='beans':
                fixed['rigid'] = old.pop(key)['user']
            if key in done:
                row = done.pop(key)['views']
                assert set(row)==set(slots)
                for t,x in slots.items():
                    validate_cached(g,row[t],order,x)
                    if t in fixed:
                        assert all(row[t][field]==value for field,value in fixed[t].items())
                continue
            views = {}
            for t,x in slots.items():
                if t in fixed:
                    views[t] = finish(g,fixed[t],order,x)
                else:
                    views[t] = g.run('knn',order,x,True)
            write(out,dict(key=key,domain=name,views=views))
            if i%80==0 or i==1:
                print(study,i,'/',SIZES[study],g.report())
    assert not old and not done and not plan and list(existing(path))==seen and len(seen)==SIZES[study]
    freeze(F/f'{study}.sha256',[F/'plan.sha256',source,path])


if __name__=='__main__':
    if sys.argv[1]=='plan':
        plan()
    else:
        run(sys.argv[1])
