"""A full-vocabulary first letter and end marker with no assistant prefix."""
from pathlib import Path
import sys
import json
from collections import Counter

import numpy as np

from common import ROOT, H, check, jread, freeze, save
sys.path.insert(0,str(ROOT/'speak'))
from experiment import OpenReader, existing, write
from prompt import animals, arrange
from run import dataset, independent, subset
from geometry import directions, change

F = ROOT/'question'
GROUPS = ('pooled','timbre','noperch','song')
STANDARD = ('rigid','remap','broken','random','translated')
SHORT = ('rigid','broken')


def timbre_vectors():
    with np.load(ROOT/'timbre/geometry.npz') as f:
        data={(str(n),str(i)):v for n,i,v in zip(f['domain'],f['item'],f['vectors'],strict=True)}
    assert len(data)==640
    return data


def directions_for_study():
    for g,k,_,x in dataset():
        y = independent(subset(x,'song'),'centered')
        yield (g,k), change(y,'span',directions(y[:4]))


def make(x, words, extra=False):
    if x.shape[1]==3:
        x=np.pad(x,((0,0),(0,1)))
    frame=arrange.Carrier(x[:4],words)
    r = frame.place(x)
    z = dict(rigid=r.astype('f')*(5*arrange.NATIVE),
             broken=frame.place(x,broken=True).astype('f')*(5*arrange.NATIVE))
    if extra:
        z['translated']=frame.translate(r)
        z['random']=arrange.mix(x[:,:3],1000)*(5*arrange.NATIVE)
    assert np.array_equal(z['rigid'][:4],z['broken'][:4])
    return z


def all_inputs():
    anchors=arrange.vocab()[:4]
    codes=timbre_vectors()
    old=jread(ROOT/'timbre/slots.json')
    original=existing(ROOT/'speak/outputs.jsonl')
    for ((g,k),order,next_order,clips), (key,song) in zip(animals(),directions_for_study(),strict=True):
        assert key==(g,k)
        baseline=original[g,k,'user']
        assert baseline['style']=='knn' and baseline['order']==order
        x=codes.pop(key)
        pooled={tag:clips[tag][0] for tag in ('rigid','broken','translated')}
        pooled['random']=clips['span'][0]
        views={'pooled':pooled, 'timbre':make(x[0],anchors,True),
               'noperch':make(x[1],anchors), 'song':make(song,anchors)}
        for tag in ('rigid','translated','random'):
            kind='s100' if tag=='random' else tag
            assert old['.'.join([g,k,'timbre',kind])]==H(views['timbre'][tag].tobytes())
        for name,settings in views.items():
            for tag in STANDARD if name in GROUPS[:2] else SHORT:
                binding=next_order if tag=='remap' else order
                yield (g,k,name,tag),binding,settings.get(tag,settings['rigid']),baseline
    assert not codes


def plan():
    files=[ROOT/p for p in ['timbre/inputs.sha256','speak/scores.sha256','induction/codes.sha256',
                             'replica/inputs.sha256','replica/audit.sha256','timbre/geometry.sha256']]
    for p in files:
        check(p)
    fingerprints={}
    for key,order,x,ref in all_inputs():
        stamp=H(x.tobytes())
        if key[2:]==('pooled','rigid'):
            assert stamp==ref['slot_sha']
        fingerprints['/'.join(key)] = [order,stamp]
    assert len(fingerprints)==14*640
    print('Verified',len(fingerprints),'inputs')
    table=F/'slots.json'
    if table.exists():
        assert jread(table)==fingerprints
    else:
        save(table,fingerprints,True)
    freeze(F/'inputs.sha256',[*files,table,F/'ask.py',F/'measure.py',ROOT/'docs/question.md'])


def run():
    check(F/'inputs.sha256')
    path=F/'outputs.jsonl'
    old=existing(path)
    original=jread(F/'slots.json')
    order=[]
    with OpenReader() as g,path.open('a') as out:
        for i,(key,binding,x,previous) in enumerate(all_inputs(),1):
            order.append(key)
            assert original.pop('/'.join(key))==[binding,H(x.tobytes())]
            if key in old:
                record=old.pop(key)
                assert record['slot_sha']==H(x.tobytes()) and record['order']==binding
                continue
            r=g.run('knn',binding,x,True)
            if key[2:]==('pooled','rigid'):
                for attr in ['slot_sha','vector_sha','prediction','stopped','top','next_token']:
                    assert previous[attr]==r[attr]
                np.testing.assert_allclose(r['logits'],previous['logits'],rtol=0,atol=.003)
            write(out,dict(key=key,**r))
            if i==1 or i%140==0:
                print(i,'/',8960,g.report())
    assert not old and not original and list(existing(path))==order
    freeze(F/'outputs.sha256',[F/'inputs.sha256',path])


if __name__=='__main__':
    if 'test' in sys.argv:
        print(Counter(k[2:] for k,_,_,_ in all_inputs()))
    elif 'plan' in sys.argv:
        plan()
    else:
        run()
