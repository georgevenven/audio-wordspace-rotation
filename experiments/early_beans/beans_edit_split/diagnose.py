"""Exploratory analysis of temporal scores, and the fixed rule on separate recordings."""
from collections import Counter
from pathlib import Path
import csv
import json
import sys
import numpy as np
from scipy.stats import rankdata

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from analyze import TASKS
from predict import read,verify

ENCODERS=['perch','song','mel']

def loadcsv(f):
    with (ROOT/f).open(newline='') as h:
        return list(csv.DictReader(h))

def dump(name,obj):
    (ROOT/name).write_text(json.dumps(obj,indent=1,allow_nan=False)+'\n')

def measure(y,score,vote):
    assert len(y)==len(score)==len(vote)
    n=len(y)
    y=np.array(y,dtype=bool)
    v=np.array(vote,dtype=bool)
    p=int(y.sum())
    m=n-p
    hit=int((y==v).sum())
    tp=int((v&y).sum())
    tn=int((~v&~y).sum())
    return dict(n=n,positives=p,negatives=m,hits=hit,tp=tp,tn=tn,
                accuracy=hit/n,sensitivity=tp/p if p else None,specificity=tn/m if m else None,
                balanced=(tp/p+tn/m)/2 if p*m else None,
                auc=float((rankdata(score)[y].sum()-p*(p+1)/2)/(p*m)) if p*m else None)

def a_means(by):
    return {k:float(np.mean([r[k] for r in by.values()])) for k in ('accuracy','auc','balanced')}

def per_task(rows,rule):
    out={}
    for t in TASKS:
        ids=[i for i,r in enumerate(rows) if r['task']==t]
        values=[rule(i) for i in ids]
        score=[a for a,b in values]
        vote=[b for a,b in values]
        out[t]=measure([int(rows[i]['gold']) for i in ids],score,vote)
    return dict(by_task=out,mean=a_means(out))

def panel():
    rows=loadcsv('scored.csv')
    new=read('evidence.json')
    assert [r['path'] for r in rows]==[r['path'] for r in new]
    bird=np.array([r['task']=='bird-presence' for r in rows])
    y=np.array([int(r['gold']) for r in rows])
    out={}
    for enc in ENCODERS:
        digits=np.array([[int(x) for x in r[enc]] for r in new])
        methods={}
        for key,cols in [('B',[0]),('J',[1]),('E',[2]),('BJ',[0,1]),('BJE',[0,1,2])]:
            z=digits[:,cols].sum(1)
            score=np.where(bird,z,-z)
            vote=(z>=4.5*len(cols))==bird
            a=per_task(rows,lambda i:(score[i],vote[i]))
            a['correct']=int((vote==y).sum())
            a['bird_vs_others']=measure([r['taxon']=='Aves' for r in rows],z,z>=4.5*len(cols))
            if key=='BJ':
                a['astracomparison']={}
                for arm in (['t','ft'] if enc!='mel' else ['t']):
                    ratings=np.array([int(r[enc+'_'+arm+'_rating']) for r in rows])
                    same=(ratings>=5)==vote
                    correlations={}
                    for t in TASKS:
                        g=np.array([r['task']==t for r in rows])
                        correlations[t]=float(np.corrcoef(rankdata(z[g]),rankdata(ratings[g]))[0,1])
                    a['astracomparison'][arm]=dict(same_vote=int(same.sum()),rule_only_correct=int(((~same)&(vote==y)).sum()),
                        astra_only_correct=int(((~same)&(vote!=y)).sum()),rank_corr_unsigned_BJ=correlations)
            methods[key]=a
        out[enc]=methods
        a=methods['BJ']
        print('Original sample rule',enc,a['correct'],'of 480, mean task AUROC',round(a['mean']['auc'],3),
              'votes in common',a['astracomparison']['t']['same_vote'])
    dump('rule_panel.json',out)

def boot_files(files,blind,nres=10000):
    # Species resampling for the bird-versus-rest diagnostic only. The threshold is fixed.
    names,ids=np.unique([f['species'] for f in files],return_inverse=True)
    labels=np.array([f['taxon']=='Aves' for f in files])
    z=np.array([[int(blind[f['path']][enc+'_score']) for enc in ENCODERS] for f in files])
    hist=np.zeros((len(names),3,2,19))
    for j in range(3):
        np.add.at(hist,(ids,j,labels.astype(int),z[:,j]),1)
    rng=np.random.default_rng(557142)
    results=[]
    for _ in range(nres//200):
        w=rng.multinomial(len(names),[1/len(names)]*len(names),size=200)
        h=(w@hist.reshape(len(names),-1)).reshape(len(w),3,2,19)
        p=h[:,:,1,:]
        m=h[:,:,0,:]
        auc=((m.cumsum(2)-.5*m)*p).sum(2)/(p.sum(2)*m.sum(2))
        b=.5*(p[:,:,9:].sum(2)/p.sum(2)+m[:,:,:9].sum(2)/m.sum(2))
        results.append(np.stack([b,auc],axis=2))
    arr=np.vstack(results)
    assert np.isfinite(arr).all()
    def bands(x):
        return dict(zip(['balanced','auc'],np.quantile(x,[.025,.975],axis=0).T.tolist()))
    out={n:bands(arr[:,j]) for j,n in enumerate(ENCODERS)}
    out.update({'perch-vs-'+n:bands(arr[:,0]-arr[:,i]) for i,n in enumerate(ENCODERS) if i})
    return out

def transfer():
    verify('transfer_blind.sha256')
    blind={r['path']:r for r in loadcsv('transfer_blind.csv')}
    files=loadcsv('transfer_files.csv')
    q=loadcsv('transfer_questions.csv')
    assert len(files)==len({f['path'] for f in files})
    print('files',len(files),'task questions',len(q))
    result={'questions':dict(n=len(q),negatives={t:dict(Counter(f['taxon'] for f in q if f['task']==t and int(f['gold'])==0)) for t in TASKS}),
            'recordings':{}, 'question_performance':{}}
    for name,subset in [('all',files),('unseen_species',[r for r in files if int(r['unseen_species'])]),
                        ('inaturalist',[r for r in files if r['source']=='inaturalist']),
                        ('xeno-canto',[r for r in files if r['source']=='xeno-canto'])]:
        y=[r['taxon']=='Aves' for r in subset]
        by={}
        for enc in ENCODERS:
            z=np.array([int(blind[f['path']][enc+'_score']) for f in subset])
            by[enc]=measure(y,z,z>=9)
        record=dict(n=len(subset),species=len({r['species'] for r in subset}),taxa=dict(Counter(r['taxon'] for r in subset)),
                    methods=by)
        result['recordings'][name]=record
        print(name,record['n'],record['species'],record['taxa'])
        for enc,stats in by.items():
            print(enc,*[round(stats[k],4) for k in ('balanced','auc','sensitivity','specificity')])
    result['recordings']['all']['ci95']=boot_files(files,blind)
    for enc in ENCODERS:
        def decision(i):
            r=q[i]
            bird=r['task']=='bird-presence'
            v=int(blind[r['path']][enc+'_score'])
            assert ((v>=9)==bird)==int(r[enc])
            return v if bird else -v, int(r[enc])
        a=per_task(q,decision)
        a['negative_groups']={}
        for name,test in [('bird',True),('other',False)]:
            sub=[r for r in q if r['task']!='bird-presence' and int(r['gold'])==0 and (r['taxon']=='Aves')==test]
            a['negative_groups'][name]=dict(n=len(sub),correct=sum(int(r[enc])==0 for r in sub))
        result['question_performance'][enc]=a
        print('Question view',enc,a['mean'],a['negative_groups'])
    dump('transfer_summary.json',result)

if __name__=='__main__':
    panel()
    if (ROOT/'transfer_questions.csv').exists():
        transfer()
