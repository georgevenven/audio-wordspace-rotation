"""Give Glimmer calibration triplets. Lock arithmetic alternatives independently."""
from scale import *
from choices import task,freeze_jobs
CODE='ABCD'
def present(k,r):
    n=DETECTION.get(k,4)
    if k in DETECTION:return ''.join(c for c,x in zip(CODE[:n],r,strict=True) if x>=.5) or '-'
    return CODE[int(np.argmax(r))]
def grid(values):
    # Shared scale per view. Monotone, rounding all three entries in the same units.
    low=values.min(axis=(0,-1),keepdims=True)
    high=values.max(axis=(0,-1),keepdims=True)
    return np.rint(99*(values-low)/np.maximum(.01,high-low)).astype(int)
def prompt(name,axes,ask):
    n=DETECTION.get(name,4)
    ambient=len(axes)>n
    v=grid(axes)
    rows=[]
    for i,row in enumerate(v):
        tag=CODE[i] if i<n else 'ambient'
        line=' | '.join(' '.join(str(x) for x in triple) for triple in row)
        rows.append(tag+' | '+line)
    q=('Four acoustic measurements assess one recording against some references. Each triplet has three distances in this order.\n'
       'same different test\n'
       'Same is the distance to an altered copy of the reference. Different is typical for other sounds. Test is the distance to the recording. '
       'Smaller means more similar. Compare test against the two calibration distances in the same triplet. '
       'A test distance near or below same is good evidence. If same and different nearly coincide, trust that measurement less.\n')
    if ambient:q+='Ambient is just the background and can explain a weak match.\n'
    body='\n'.join(rows)+'\n'
    if ask<0:
        return task(q+body+'Exactly one matches. Which letter is the best match overall? Respond with its letter.')
    q+=('A recording can contain several reference calls or none. Seek corroboration from multiple measurements. '
        'Only accept a reference whose test distances tend to be closer to same than different.\n')
    return task(q+body+f'Is sound {CODE[ask]} present? Answer Yes or No.',symbols=['Yes','No'])

def adjust(v,n):
    x=v[:n].copy()
    if len(v)>n:x-=.4*np.maximum(v[n]-x,0.)
    return x

def predict(name,items,old):
    n=DETECTION.get(name,4)
    exposure=np.stack([r['change'] for r in items],axis=1)
    rank=np.stack([r['rank'] for r in items],axis=1)
    x=adjust(exposure,n)
    # The legacy method measured 0.75 at its decision boundary.
    priors=np.clip(np.asarray(old['scale'])/1.5,-1.5,2.5)
    assert priors.shape==(n,5)
    av=x.mean(-1)
    old_plus=np.column_stack([priors[:,0],(priors[:,1]+av[:,1])*.5,
                               priors[:,2],priors[:,3],av[:,0],priors[:,4]])
    fusion=old_plus.mean(1)
    rule=dict(calibrated=x.mean((1,2)),EAT=av[:,0],AVES=av[:,1],
              whole=x[:,:,0].mean(1),focus=x[:,:,1].mean(1),
              background=adjust(rank[:,:,2],n).mean(1)/1.5,
              standardized=adjust(rank[:,:,:2],n).mean((1,2))/1.5,
              fusion=fusion,without_perch=old_plus[:,:-1].mean(1))
    return dict(pred={k:present(name,v) for k,v in rule.items()},
                calibrated=rule['calibrated'].round(7).tolist(),fusion=fusion.round(7).tolist())

def main():
    check(HOME/'evidence.sha256')
    check(ROOT/'sequence/inputs.sha256')
    table=jread(HOME/'evidence.json')
    jobs={};control={}
    for k,t in NAMES.items():
        old=jread(ROOT/f'sequence/{k}-distances.json')
        control[k]={}
        for r in jread(D/(t+'.json')):
            key=r['id']
            a=[table[m][k][key] for m in MODELS]
            axes=np.concatenate([z['axes'] for z in a],axis=1)
            assert axes.shape==(len(r['paths'])-1,4,3)
            for ask in (range(DETECTION[k]) if k in DETECTION else [-1]):
                jobs[f'{k}/{key}/{ask}']=prompt(k,axes,ask)
            control[k][key]=predict(k,a,old[key])
    assert len(jobs)==2040
    dest=HOME/'arithmetic.json'
    if dest.exists():assert jread(dest)==control
    else:save(dest,control,True)
    freeze_jobs(HOME/'ratings',jobs,['counterparts/evidence.sha256','counterparts/arithmetic.json','sequence/inputs.sha256',
         'counterparts/readout.md','counterparts/prepare.py','counterparts/grade.py'])
if __name__=='__main__':main()
