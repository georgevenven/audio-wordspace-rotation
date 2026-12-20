"""Non-LLM inference with domain rules. Manual coding of candidate text, no reference audio or keys.
Each entry covers duration (ms), peak energy band (Hz), harmonicity, modulation, shape and spacing.
Ranges express ordinary interpretations of the option texts, with soft penalties outside them.
"""
from common import *
import re,math,numpy as np
# Entries indexed by the strings of the 25 descriptions, never by class IDs or item labels.
SPEC=[
 ((35,130),(200,750),1,0,'',None),
 ((520,1100),None,1,0,'down',500),
 ((230,370),(1000,1400),1,0,'flat',None),
 ((80,215),(600,2300),1,1,'down',None),
 ((300,520),(950,1450),.5,1,'flat',200),
 ((380,710),None,1,1,'end',None),
 ((240,560),(180,1000),-1,0,'',None),
 ((90,320),None,0,0,'down',None),
 ((300,690),None,1,1,'down',400),
 ((70,420),(250,1000),-1,-1,'',None),
 ((70,420),(250,1100),0,-1,'',None),
 ((470,930),None,0,.5,'down',None),
 ((140,530),None,0,.5,'up',None),
 ((440,1100),(470,780),0,0,'',None),
 ((40,130),(180,800),.5,0,'',None),
 ((470,1120),None,1,-1,'down',None),
 ((15,67),None,0,0,'',None),
 ((60,155),(570,1660),-1,0,'up',None),
 ((450,1100),(850,2600),1,1,'flat',1000),
 ((640,1300),(1250,1840),-1,0,'flat',None),
 ((100,720),None,0,1,'',None),
 ((75,220),(900,2350),1,.5,'flat',1100),
 ((70,320),(200,1400),-1,1,'down',None),
 ((150,820),(880,2110),1,.5,'arch',None),
 ((50,150),(270,630),0,0,'',None)
]
def dist(x,ab):
    if not ab:return 0.
    lo,hi=ab
    z=np.log(max(float(x),1));m=np.log(lo);n=np.log(hi)
    return max(0,z-n,m-z)+.25*abs(z-(m+n)*.5)+.09*(n-m)
def match(f,c,only_time=False):
    (dur,band,harm,am,shape,spacing)=c
    d=dist(f['duration'],dur)
    if only_time:return -float(d)
    p=dist(f['peak'],band)
    levels=np.array(f['trace'])[:,0].astype(float)
    delta=np.log(max(1,levels[-1])/max(1,levels[0]))
    cue=0
    if shape in ['down','up','end']:cue=np.clip(delta*2,-1,1)*(-1 if shape=='down' else 1)
    if shape=='flat':cue=np.clip(.5-np.std(np.log(levels))*3,-1,1)
    if shape=='arch':cue=np.clip(2*np.log(max(levels)/np.mean(levels[[0,-1]]))-.25,-1,1)
    width=(f['harmonic']-50)/50
    mod=np.clip((f['depth']-3.)/4+.35*bool(f['rate']),-1,1)
    space=abs(np.log(f['spacing']/spacing)) if spacing and f['spacing'] else 0.
    return float(-2.5*d-1.9*p+.42*width*harm+.33*mod*am+.32*cue-.6*space)
def run():
    rows=jread(D/'crow-description.json')
    opts=lambda q:re.findall(r'^[A-D]\) (.*)$',q,re.M)
    names=sorted({s for r in rows for s in opts(r['question'])})
    spec=dict(zip(names,SPEC,strict=True));save(C/'constraints.json',spec)
    scores={}
    path=C/'evidence_mel.json';features=jread(path)
    for r in rows:
        key=r['id'];f=features[key]['feature']
        data={}
        for method in ['rule_time','rule']:
            q=opts(r['question']);assert len(q)==4
            s=[match(f,spec[o],method=='rule_time') for o in q]
            data[method]=dict(logits=s,top='ABCD'[np.argmax(s)])
        scores[key]=data
    save(C/'rule_scores.json',scores)
    freeze(C/'rules.sha256',[Path(__file__),C/'constraints.json',C/'rule_scores.json',path])
if __name__=='__main__':run()
