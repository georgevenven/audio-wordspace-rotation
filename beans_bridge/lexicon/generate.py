"""Construct stimuli without model outputs. Record the source-disjoint construction."""
from common import *
from collections import defaultdict
import csv,numpy as np
EXP=ROOT/'lexicon'
ESC=Path('/home/george-vengrovski/Documents/data/zero_shot_tasks/esc50/ESC-50-master')
FEATURES=BASE/'esc/feats.npz'
M=ESC/'meta/esc50.csv'
def main():
    rng=np.random.default_rng(190431)
    rows=list(csv.DictReader(M.open()))
    files=[r['filename'] for r in rows]
    with np.load(FEATURES,allow_pickle=False) as bank:assert bank['files'].tolist()==files
    sources=defaultdict(list)
    for i,r in enumerate(rows):sources[r['src_file']].append(i)
    supply=defaultdict(list)
    for s in sorted(sources):
        i=int(rng.choice(sources[s]))
        supply[rows[i]['category']].append(i)
    for group in supply.values():rng.shuffle(group)
    patterns=[]
    while len(patterns)<32:
        v=np.array([0,1,1,2,2,3,3])
        rng.shuffle(v)
        if v[1]!=v[5] and tuple(v) not in patterns:patterns.append(tuple(v))
    episodes={};answer={};stems=[]
    for block,v in enumerate(patterns):
        for rotation in range(4):
            labels=(np.array(v)+rotation)%4
            # Class selection is independent of the event order and the meanings.
            top=sorted(supply,key=lambda k:len(supply[k])+rng.uniform(-1.,1.),reverse=True)[:4]
            rng.shuffle(top)
            ref=[supply[s].pop() for s in top]
            ev=[supply[top[k]].pop() for k in labels]
            key=rank('vocab/task',str(block)+'/'+str(rotation))[:18]
            episodes[key]=dict(support=ref,query=ev)
            answer[key]=dict(block=block,labels=labels.tolist())
            stems.extend(rows[i]['src_file'] for i in ref+ev)
    assert len(stems)==len(set(stems))==1408
    assert len(episodes)==128
    cases={k:episodes[k] for k in sorted(episodes)}
    payload=dict(sources=len(stems),classes=len(supply),csv_sha=hashfile(M),archive_sha=hashfile(FEATURES))
    for key,obj in [('cases',cases),('key',answer),('origin',payload)]:
        p=EXP/(key+'.json')
        if p.exists():assert obj==jread(p)
        else:save(p,obj,True)
    freeze(EXP/'design.sha256',[ROOT/'docs/lexicon.md',EXP/'generate.py',EXP/'cases.json',EXP/'key.json',EXP/'origin.json',ROOT/'common.py'])
    print(len(episodes),'episodes',len(set(stems)),'sources',len(set(rows[i]['category'] for x in cases.values() for i in x['support'])),'categories')
if __name__=='__main__':main()
