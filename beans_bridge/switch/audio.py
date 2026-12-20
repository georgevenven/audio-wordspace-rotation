"""A fixed six-word calibration from spoken text, prior to receiving any human test signal."""
from common import *
from collections import defaultdict
import sys
sys.path.insert(0,str(ROOT/'compass'))
import speech
import features as hubert
import numpy as np
import torch
import time
from pathlib import Path

HERE=ROOT/'switch'
CACHE=ROOT/'cache/switch'
WORDS=['yes','no','on','off','go','stop']
def fixed(p,value):
    if p.exists():assert jread(p)==value
    else:save(p,value,True)

def pairs(metadata):
    by_speaker=defaultdict(lambda:defaultdict(dict))
    for k,v in metadata.items():
        corpus=by_speaker[v['group']][v['word']]
        corpus[v['sha']]=min(k,corpus.get(v['sha'],k))
    key={};pairings={};blocks=0
    for group,d in sorted(by_speaker.items()):
        n=min(len(d[w]) for w in WORDS)
        for j in range(n):
            ks=[d[w][sorted(d[w])[j]] for w in WORDS]
            assert len(set(metadata[k]['sha'] for k in ks))==6
            for req in range(4):
                for reply in range(2):
                    event=rank('switch-crossing',str((ks[req+2],ks[reply])))[:24]
                    assert event not in key
                    key[event]=dict(group=group,block=j,request=req,reply=reply)
                    pairings[event]=[ks[req+2],ks[reply]]
            blocks+=1
    identities=[x['sha'] for x in metadata.values()]
    print('records',len(metadata),'distinct',len(set(identities)),'groups',len(by_speaker))
    print('complete sets',blocks,'pairs',len(key),'complete groups',sum(r['block']==0 for r in key.values())//8)
    print('word sizes',Counter(x['word'] for x in metadata.values()))
    fixed(HERE/'pairings.json',{k:pairings[k] for k in sorted(pairings)})
    fixed(HERE/'pair-truth.json',key)

def setup():
    CACHE.mkdir(parents=True,exist_ok=True)
    assert hashfile(speech.TEST)==speech.TEST_HASH and hashfile(speech.HUBERT)==speech.MODEL_HASH
    # Only swap the word list in this process. The actual generator is unchanged.
    speech.LEX=WORDS
    synth,reference=speech.dictionary()
    assert len(synth)==6*36
    spoken={};metadata={}
    for key,wav,info in speech.public():
        assert key not in spoken and np.max(np.abs(wav))>.0001
        spoken[key]=wav;metadata[key]=info
    assert len(spoken)==2435
    pairs(metadata)
    fixed(HERE/'synthetic.json',reference);fixed(HERE/'truth.json',metadata)
    for name,items in [('speech',spoken),('artificial',synth)]:
        path=CACHE/(name+'.npz')
        if path.exists():
            with np.load(path) as f:
                assert sorted(items)==f.files and all(np.array_equal(f[k],y) for k,y in items.items())
        else:np.savez(path,**{k:items[k] for k in sorted(items)})
    origin=dict(generator=hashfile(speech.LIB),weights=speech.MODEL_HASH,test=speech.TEST_HASH,
        waves={n:hashfile(CACHE/(n+'.npz')) for n in ['speech','artificial']})
    fixed(HERE/'origin.json',origin)
    freeze(HERE/'design.sha256',[HERE/x for x in ['origin.json','synthetic.json','truth.json','pair-truth.json','pairings.json']]+[
        Path(__file__),ROOT/'compass/speech.py',ROOT/'compass/features.py',ROOT/'docs/switch.md'])

def extract():
    torch.set_num_threads(2)
    check(HERE/'design.sha256')
    for name,val in jread(HERE/'origin.json')['waves'].items():assert hashfile(CACHE/(name+'.npz'))==val
    hubert.STORE=CACHE
    model=hubert.encoder()
    # Only the artificial dictionary has word labels here. Human utterances are keyed by digests.
    raw=hubert.features(model,'artificial')
    meta=jread(HERE/'synthetic.json')
    bank=hubert.unit(np.stack([np.mean([raw[k] for k in sorted(raw) if meta[k]['word']==w],axis=0) for w in WORDS]))
    voice=hubert.features(model,'speech')
    signals=np.stack([voice[k] for k in sorted(voice)])
    print('vectors',bank.shape,signals.shape,np.isfinite(signals).all())
    assert np.isfinite(signals).all() and bank.shape==(6,2304) and signals.shape==(2435,2304)
    values=dict(prototypes=bank,signal=signals,keys=np.asarray(sorted(voice)))
    dest=HERE/'acoustics.npz'
    if dest.exists():
        with np.load(dest) as f:assert all(np.array_equal(x,f[k]) for k,x in values.items())
    else:np.savez(dest,**values)
    freeze(HERE/'acoustics.sha256',[dest,HERE/'design.sha256'])
if __name__=='__main__':
    setup();extract()
