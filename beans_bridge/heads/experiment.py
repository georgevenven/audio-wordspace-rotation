"""Record original, donor and interchangeable last-token signals without task outcomes."""
from identify import *
import os
from itertools import combinations

def additional_group():
    z=np.load(F/'selected.npz')
    answer=jread(F/'selection.json')
    original=masks(answer)
    x=z['attention'][:,:,:,4:].astype(float)
    total=x.sum(-1)
    hit=(x*np.eye(4)[z['gold'],None,None]).sum(-1)
    delta=(hit-(total-hit)/3).mean(0)
    mass=total.mean(0)
    choices=np.argwhere((delta<.3) & (original['selected']==0))
    row,col=linear_sum_assignment(abs(mass[original['selected']>0][:,None]-mass[tuple(choices.T)][None,:]))
    group=choices[col]
    extra=np.zeros_like(original['selected'])
    extra[tuple(group.T)]=1
    assert extra.sum()==16 and not (extra&original['selected']).any()
    details=dict(heads=group.tolist(),mean_attention=float(mass[extra>0].mean()),
        mean_selectivity=float(delta[extra>0].mean()),
        overlap={k:int((extra&v).sum()) for k,v in original.items()})
    dest=F/'mass-control.json'
    if dest.exists():assert jread(dest)==details
    else:save(dest,details)
    return {**original,'mass':extra}

def rows():
    for stage in ['tokens','gaussian']:
        for i,(x,_) in enumerate(artificial(stage)):
            yield stage,str(i),x,None
    for name,k,x,y in animal_stream():
        yield name,k,y,x

def baseline(d):
    f=ROOT/'induction/predictions.jsonl'
    for r in map(json.loads,f.read_text().splitlines()):
        if r['key'][2:]==['centered','s100']:
            d[tuple(r['key'][:2])]=r
    assert len(d)==640

def read_existing(path):
    if not path.exists():return {}
    d={}
    for line in path.read_text().splitlines():
        value=json.loads(line)
        key=tuple(value['key'])
        assert key not in d
        d[key]=value
    return d

def sum_received(weights,mask):
    # Keep separate totals for keys and the next letter token. No normalization across examples.
    return {name:weights[v>0].astype(float).sum(0).tolist() for name,v in mask.items()}

def serialize(a):
    return a.logits.astype(float).tolist()

def parity(g,x,a,earlier):
    assert earlier['vector_sha']==H(x.tobytes())
    assert g.template_hash==earlier['input_sha']
    old=np.asarray(earlier['logits'])
    gap=float(abs(old-a.logits).max())
    assert gap<.05,gap
    return dict(max_logit=gap,same_top=bool(old.argmax()==a.logits.argmax()))

def test(g,key,x,y,groups,projected,centered,need_check):
    primary=g.prepare(x,key[0]=='tokens')
    altered=g.rotate(primary)
    assert np.array_equal(altered[-1],primary[-1])
    assert np.array_equal(altered[g.where],primary[g.where])
    assert np.array_equal(altered[g.symbols],primary[np.roll(g.symbols,-1)])
    rec=g.run(primary,measure=True,validate=need_check)
    alt=g.run(altered,measure=True)
    entry=dict(key=key,primary_sha=H(primary.tobytes()),donor_sha=H(altered.tobytes()),
        scores=dict(original=serialize(rec),donor=serialize(alt)),
        mass=dict(original=sum_received(rec.weights,groups),donor=sum_received(alt.weights,groups)))
    if need_check:
        assert rec.error['relative']<.02 and rec.error['worst_layer']<.07
        entry['attention_check']=rec.error
        unchanged=g.run(primary,rec.heads,ALL)
        entry['self_check']=float(np.max(np.abs(rec.logits-unchanged.logits)))
        assert entry['self_check']<.015
    for tag,mask in {**groups,'full':ALL}.items():
        z=g.run(primary,alt.heads,mask)
        entry['scores'][tag]=serialize(z)
    entry['full_check']=float(np.max(np.abs(np.asarray(entry['scores']['full'])-alt.logits)))
    assert entry['full_check']<.015
    if y is not None:
        receiver=g.prepare(y)
        assert np.array_equal(receiver[:-1],primary[:-1])
        before=g.run(receiver,measure=True)
        entry['center_sha']=H(receiver.tobytes())
        entry['scores']['center']=serialize(before)
        entry['mass']['center']=sum_received(before.weights,groups)
        entry['projected_parity']=parity(g,primary,rec,projected[key])
        entry['center_parity']=parity(g,receiver,before,centered[key])
        for tag in ['selected','matched','random','mass']:
            a=g.run(receiver,rec.heads,groups[tag])
            b=g.run(primary,before.heads,groups[tag])
            entry['scores']['add_'+tag]=serialize(a)
            entry['scores']['remove_'+tag]=serialize(b)
        swaps=[]
        for i,j in combinations(range(4),2):
            donor=primary.copy()
            u,v=g.symbols[[i,j]]
            donor[[u,v]]=primary[[v,u]]
            assert np.flatnonzero(np.any(primary!=donor,axis=1)).tolist()==[u,v]
            changed=g.run(donor)
            pieces=dict(pair=[i,j],sha=H(donor.tobytes()),donor=serialize(changed))
            for tag in ('selected','matched','mass'):
                pieces[tag]=serialize(g.run(primary,changed.heads,groups[tag]))
            swaps.append(pieces)
        entry['swaps']=swaps
    return entry

def plan():
    for p in [F/'selected.sha256',ROOT/'span/beans.sha256',ROOT/'induction/predictions.sha256']:
        check(p)
    groups=additional_group()
    freeze(F/'inputs.sha256',[F/'selected.sha256',ROOT/'span/beans.sha256',F/'mass-control.json',
        ROOT/'induction/predictions.sha256',Path(__file__),F/'grade.py',ROOT/'docs/swaps.md'])
    return groups

def main():
    groups=plan()
    p=F/'outputs.jsonl'
    projected=trial_readings();centered={}
    baseline(centered)
    done=read_existing(p)
    count=Counter()
    order=[]
    with Monitor() as g,p.open('a') as out:
        for i,(name,k,x,y) in enumerate(rows()):
            key=(name,k)
            order.append(key)
            count[name]+=1
            if key in done:
                assert done[key]['primary_sha']==H(g.prepare(x,name=='tokens').tobytes())
                continue
            item=test(g,key,x,y,groups,projected,centered,count[name]<=4 or count[name]%50==0)
            print(json.dumps(item,allow_nan=False,separators=(',',':')),file=out,flush=True)
            if count[name]==1 or count[name]%20==0:
                print(i+1,'/ 896',name,count[name],g.report(),flush=True)
    done=read_existing(p)
    assert list(done)==order and len(order)==896
    freeze(F/'locked.sha256',[p,F/'inputs.sha256'])
    print('Locked',count,flush=True)
if __name__=='__main__':
    if 'plan' in sys.argv:print({k:int(v.sum()) for k,v in plan().items()})
    else:main()
