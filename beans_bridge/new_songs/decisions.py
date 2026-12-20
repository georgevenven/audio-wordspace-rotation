"""Separate decoding from grading. No human syllable annotations are accessed here."""
import sys

import numpy as np
from common import ROOT,H,jread,save,check,freeze
from questions import F,ALL,FREE,LISTS,PILOT,dataset,saved
from select_audio import load
from evaluation import interpret
from grade import parse as parse_rows
from parse_states import center,segment

OTHERS=('other',)
METHODS=(*FREE,*OTHERS,*LISTS,'printed','ward','frequent_ward','null_ward','single')


def design():
    deps=[F/'questions.py',F/'attend.py',F/'decisions.py',F/'scores.py',F/'acoustic_match.py',
          F/'summaries.py',ROOT/'docs/song-validation.md',ROOT/'docs/song-validation-attention.md',
          ROOT/'song_groups/grade.py',ROOT/'song_attention/plan.sha256',ROOT/'song_residual/plan.sha256',
          ROOT/'song_states/inputs.sha256',ROOT/'syllables/scores.sha256']
    for p in deps:
        if p.suffix=='.sha256':
            check(p)
    letters,bad=parse_rows('1 A\n3 A\n2 B\n3 C',4)
    assert letters=={0:'A',2:'A',1:'B'} and len(bad)==3
    freeze(F/'grade-plan.sha256',deps)


def free_decision(reply):
    x,motif,bad=interpret(reply['answer'])
    expanded,_,_=interpret(reply['answer'],True)
    return dict(units=x,bad=bad,motif=motif,expanded=expanded,proposals=len(x),ended=reply['ended'])


def group_decision(reply,times,order):
    n=len(times)
    assignments,bad=parse_rows(reply['answer'],n)
    assert sorted(order)==list(range(n))
    y=[None]*n
    for i,v in assignments.items():
        y[order[i]]=v
    return dict(units=[[*times[j],v] for j,v in enumerate(y) if v is not None],
                bad=bad,proposals=n,ended=reply['ended'],labels=y)


def comparison(z,times,constant=False):
    if constant:
        song=[[*pair,'X'] for pair in times]
    else:
        song=segment(center(z,False),times,False)['ward']
    return dict(units=song,proposals=len(times),ended=True,bad=[])


def main():
    check(F/'replies.sha256')
    check(F/'grade-plan.sha256')
    check(F/'representations.sha256')
    plans=jread(F/'prompts.json')
    outputs=saved(F/'replies.jsonl')
    tables=jread(F/'representations.json')
    results={}
    for c,info in dataset().items():
        z=load(c)
        data={}
        times=tables[c]['timing']
        for condition in ALL:
            policy=plans[c][condition]
            reply=outputs[c,condition]
            assert policy['sha']==reply['sha']
            if condition in FREE:
                data[condition]=free_decision(reply)
                continue
            k=condition if condition in ('frequent','null') else 'energy'
            data[condition]=group_decision(reply,times[k],policy['order'])
        group=sorted(k for k in tables if k[0]==c[0])
        next_id=group[(group.index(c)+1)%len(group)]
        data['other']=free_decision(outputs[next_id,'full'])
        data['other']['donor']=next_id
        data['printed']=group_decision(outputs[c,'primary'],times['energy'],list(range(len(times['energy']))))
        data['single']=comparison(z,times['energy'],True)
        for label,k in (('ward','energy'),('frequent_ward','frequent'),('null_ward','null')):
            data[label]=comparison(z,times[k])
        assert sorted(data)==sorted(METHODS)
        results[c]=data
    p=F/'calls.json'
    if p.exists():
        assert jread(p)==jread_after_formatting(results)
    else:
        save(p,results,True)
    print(len(results),'recordings',len(METHODS),'scoring conditions')
    freeze(F/'calls.sha256',[F/'grade-plan.sha256',F/'replies.sha256',F/'representations.sha256',p])


def jread_after_formatting(x):
    import json
    return json.loads(json.dumps(x,allow_nan=False))


if __name__=='__main__':
    design() if 'plan' in sys.argv else main()
