"""Measure actual word retrieval and execution of different map instructions on fixed sounds."""
from play import *
from metrics import compare,csvout,interval,boot_means

def report(items,pred,y,pivot):
    group=[r['group'] for r in items]
    score={k:np.array([r[k]==r[y] for r in items]) for k in pred}
    keep=np.array([r['first'] for r in items],dtype=bool)
    out=dict(accuracy=compare(score,pivot,group),
        counts={k:np.bincount([r[k] for r in items],minlength=4).tolist() for k in [y,*pred]},
        distinct=compare({k:a[keep] for k,a in score.items()},pivot,np.asarray(group)[keep]))
    for k,a in score.items():
        out['accuracy'][k]['macro']=float(np.mean([a[np.array([r[y]==i for r in items])].mean() for i in range(4)]))
    return out

def main():
    check(J/'inputs.sha256');check(J/'answers.sha256');settings()
    pred=verify()
    key=jread(J/'key.json')
    text=jread(J/'text.json')
    assert len(text)==192
    result={'text':{k:float(np.mean([r['gold']==r['top'] for r in text if r['kind']==k])) for k in ['key','direction']}}
    table=[];seen=set()
    with np.load(J/'vectors.npz') as data:
        ref=data['dictionary']
        for k,v in zip(data['keys'],data['samples'],strict=True):
            k=str(k)
            info=key[k]
            y=LEX.index(info['word'])
            b=board(k)
            rec={arm:pred[k,arm] for arm in ROUTES}
            cols={arm:CODES.index(r['top']) for arm,r in rec.items()}
            cols['unrotated']=cols['cycle']
            cols['cycle']=(cols['cycle']-1)%4
            cols['map_raw_remap']=cols['remap']
            cols['remap']=(cols['remap']-1)%4
            cols['average']=int(np.mean([soft(rec[k]['logits']) for k in ROUTES[:3]],axis=0).argmax())
            h=independent(np.vstack([ref,v]),'centered')
            cols['nearest']=int(np.argmax(h[:4]@h[4]))
            cols['raw_nearest']=int(np.argmax(ref@v))
            cols['nearest_rule']=b[cols['nearest']]
            cols['letter_rule']=b[cols['s100']]
            cols['average_rule']=b[cols['average']]
            assert rec['remap']['signal_sha']==rec['map']['signal_sha']==rec['s100']['signal_sha']
            row=dict(item=k,group=info['group'],first=int(info['sha'] not in seen),truth=y,identity=b[y],
                map_assignment=''.join(CODES[z] for z in b),**cols)
            table.append(row)
            seen.add(info['sha'])
    assert len(seen)==1595 and len(table)==1639
    result['samples']=len(table);result['distinct']=len(seen);result['speakers']=len({r['group'] for r in table})
    result['direction']=report(table,[*ROUTES[:6],'unrotated','average','nearest','raw_nearest'],'truth','average')
    result['map']=report(table,['map','remap','map_raw_remap','map_broken','nearest_rule','letter_rule','average_rule'],'identity','map')
    groups=[r['group'] for r in table]
    checks=dict(rebind=('s100','cycle'),audio_vs_nearest=('average','nearest'),
                remap=('map','remap'),same_audio_route=('map','letter_rule'))
    effects={}
    for k,(a,b) in checks.items():
        v=np.equal([r[a] for r in table],[r[b] for r in table])
        effects[k]=dict(agreement=float(v.mean()),ci95=interval(boot_means(v,groups)))
    effects['both_maps_correct']=float(np.mean([r['map']==r['identity']==r['remap'] for r in table]))
    result['checks']=effects
    save(J/'scores.json',result)
    csvout(J/'scored.csv',table)
    freeze(J/'scores.sha256',[J/'scores.json',J/'scored.csv',J/'answers.sha256',ROOT/'metrics.py'])
    for arm in ['direction','map']:
        print(arm,{k:round(s['score'],4) for k,s in result[arm]['accuracy'].items()})
    print(result['text'],effects)
if __name__=='__main__':main()
