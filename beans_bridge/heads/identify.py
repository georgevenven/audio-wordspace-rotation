"""Locate candidate retrieval heads on text only and fix matched controls."""
from probe import *
from scipy.optimize import linear_sum_assignment

def design():
    inputs=[F/path for path in ['compile.sh','hooks.cpp','probe.py','identify.py']]
    inputs+=[ROOT/p for p in ['tools/read.cpp','tools/vectors.cpp','induction/carrier.py',
        'induction/selection.sha256','span/inputs.sha256','docs/heads.md']]
    freeze(F/'design.sha256',inputs)

def masks(answer):
    out={}
    for name,group in answer['heads'].items():
        mask=np.zeros((LAYERS,HEADS),np.uint8)
        for layer,h in group:mask[layer,h]=1
        assert int(mask.sum())==len(group)
        out[name]=mask
    return out

def identify(weights,goals):
    # Average attention to the matching successor minus the average of its three peers.
    assert weights.shape==(256,LAYERS,HEADS,8)
    x=weights[:,:,:,4:].astype(float)
    total=x.sum(-1)
    hit=(x*np.eye(4)[goals,None,None]).sum(-1)
    contrast=(hit-(total-hit)/3).mean(0)
    mass=total.mean(0)
    rank=np.argsort(-contrast.ravel(),kind='stable')
    chosen=[]
    for p in rank.tolist():
        layer,h=divmod(p,HEADS)
        if sum(i==layer for i,j in chosen)<4:chosen.append((layer,h))
        if len(chosen)==16:break
    controls=[];random=[]
    rng=np.random.default_rng(59002)
    for l,group in sorted(set((i,j//16) for i,j in chosen)):
        query=[h for i,h in chosen if i==l and h//16==group]
        options=[j for j in range(group*16,(group+1)*16) if (l,j) not in chosen]
        dist=abs(mass[l,query][:,None]-mass[l,options][None,:])
        row,col=linear_sum_assignment(dist)
        controls.extend((l,options[j]) for j in col.tolist())
        cand=[j for j in options if (l,j) not in controls]
        random.extend((l,j) for j in rng.choice(cand,len(query),replace=False).tolist())
    groups={'four':chosen[:4],'selected':chosen,'matched':controls,'random':random}
    assert len(set(chosen+controls+random))==48
    for group in (controls,random):
        assert Counter((l,h//16) for l,h in group)==Counter((l,h//16) for l,h in chosen)
    return dict(heads=groups,mass={k:float(np.mean([mass[l,h] for l,h in v])) for k,v in groups.items()},
        delta={k:float(np.mean([contrast[l,h] for l,h in v])) for k,v in groups.items()})

def execute(g):
    design()
    if (F/'selected.sha256').exists():
        check(F/'selected.sha256')
        return jread(F/'selection.json')
    weights=[];goals=[];logits=[];verification=[]
    for i,(w,y) in enumerate(artificial('select')):
        a=g.run(g.prepare(w,True),measure=True,validate=i<3)
        if i<3:
            verification.append(a.error)
            assert a.error['relative']<.02 and a.error['worst_layer']<.07
        weights.append(a.weights); goals.append(y);logits.append(a.logits)
        if (i+1)%32==0: print('Words',i+1,g.report(),flush=True)
    goals=np.asarray(goals);weights=np.stack(weights);logits=np.stack(logits)
    out=identify(weights,goals)
    out['checks']=verification
    out['word_lookup_correct']=int(np.sum(np.argmax(logits,1)==goals))
    out['n']=len(goals)
    out['attention_shape']=list(weights.shape)
    p=F/'selected.npz'
    np.savez_compressed(p,attention=weights,gold=goals,logits=logits)
    save(F/'selection.json',out)
    freeze(F/'selected.sha256',[F/'design.sha256',p,F/'selection.json'])
    print('Selection',out,flush=True)
    return out

if __name__=='__main__':
    if 'dry' in sys.argv:
        a=identify(np.random.default_rng(5).uniform(0,.1,(256,LAYERS,HEADS,8)),np.arange(256)%4)
        print(a['mass'],{k:int(x.sum()) for k,x in masks(a).items()})
    else:
        with Monitor() as model:execute(model)
