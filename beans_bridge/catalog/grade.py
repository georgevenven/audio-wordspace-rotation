"""Paired comparisons with equal weight per taxon and recording-cluster resampling."""
from embeddings import *
from metrics import *
def frozen(arm):
    check(CAT/'blind.sha256')
    check(CAT/'dictionary/answers.sha256')
    check(P/'locked.sha256')
    info=jread(CAT/'probabilities.json')
    priors=jread(P/'blind.json')
    if arm=='vector':
        check(CAT/'vector-answers.sha256')
        check(CAT/'vector-inputs.sha256')
        _,_,_,obs=audit()
    else:assert arm=='taxonomy'
    predictions={}
    for j,t in enumerate(LABELS):
        for r in jread(D/(t+'.json')):
            s=Path(r['paths'][0]).stem
            key=r['id'];v=info[s]
            p={m:bool(v[m][j]>PRIOR[j]) for m in ['soft','hard','shuffled','top','native']}
            p.update(registry=priors[key]['tta'],ranked_names=priors[key]['names'],
                single_vote=bool(dominant(v).mean(0).argmax()==j))
            if arm=='vector':
                p.update({m:obs[key,m]['top']=='Yes' for m in MODES[:-1]})
                p['dominant']=obs[s,'dominant']['top']=='ABCD'[j]
            predictions[key]=p
    assert len(predictions)==4940
    store=CAT/(arm+'-predictions.json')
    if store.exists():assert jread(store)==predictions
    else:save(store,predictions,True)
    freeze(CAT/(arm+'-locked.sha256'),[store,CAT/'blind.sha256',P/'locked.sha256']+([CAT/'vector-answers.sha256'] if arm=='vector' else []))
    return predictions
def dictionary_report():
    mat=matrix()
    assert hashfile(BASE/'beans_gap/perch/groups.csv')=='f7e5909095c338a4975457f2052bd7080328d7ee379aeedbf328059a4c6bf6ea'
    reg=list(csv.DictReader((BASE/'beans_gap/perch/groups.csv').open()))
    assert [r['name'] for r in reg]==jread(CAT/'names.json')
    classes=['Aves','Amphibia','Mammalia','Insecta','Other']
    truth=np.array([classes.index(r['group']) if r['group'] in classes else 4 for r in reg])
    predicted=np.where(mat[:,4:8].sum(1)>0,mat[:,4:8].argmax(1),4)
    counts=np.zeros((5,5),dtype=int)
    np.add.at(counts,(truth,predicted),1)
    good=np.array([len(r['name'].split())==2 and y<4 for r,y in zip(reg,truth)])
    report=dict(labels=classes,rows_registry_columns_glimmer=counts.tolist(),rows=len(reg),
        agreement=float(np.mean(predicted==truth)),in_scope_binomials=int(good.sum()),binomial_agreement=float(np.mean(predicted[good]==truth[good])))
    print('dictionary vs registry',report)
    save(CAT/'dictionary-audit.json',report)
def grade(arm):
    predictions=frozen(arm)
    pivot='soft' if arm=='taxonomy' else 'lexical'
    methods=list(next(iter(predictions.values())))
    by={};allrows=[]
    for t in LABELS:
        rows=jread(D/(t+'.json'))
        ref=reference(rows)
        y=np.array([s.strip().lower().rstrip('. ') for s in ref])
        assert set(y)=={'yes','no'}
        gold=y=='yes'
        p={m:np.array([predictions[r['id']][m] for r in rows]) for m in methods}
        files=[Path(r['paths'][0]).stem for r in rows]
        stats=compare({m:x==gold for m,x in p.items()},pivot,files)
        for m,x in p.items():
            assert abs(stats[m]['score']-top1_accuracy(list(np.where(x,'yes','no')),list(y)))<1e-10
            stats[m].update(sensitivity=float(x[gold].mean()),specificity=float((~x[~gold]).mean()))
        by[t]=dict(n=len(rows),positives=int(gold.sum()),scores=stats)
        print(t,{k:round(v['score'],4) for k,v in stats.items()})
        for i,r in enumerate(rows):
            allrows.append(dict(id=r['id'],task=t,audio=files[i],gold=int(gold[i]),**{k:int(x[i]) for k,x in p.items()}))
    # Reduce groups before resampling to keep memory bounded.
    index=np.unique([r['audio'] for r in allrows],return_inverse=True)[1]
    z=np.zeros((int(index.max())+1,len(LABELS),len(methods)+1))
    for i,r in zip(index,allrows):
        z[i,LABELS.index(r['task'])]+=[int(r[m]==r['gold']) for m in methods]+[1]
    rng=np.random.default_rng(8273);out=[]
    for i in range(0,9999,64):
        ix=rng.integers(0,len(z),size=(min(64,9999-i),len(z)))
        weights=np.array([np.bincount(x,minlength=len(z)) for x in ix])
        total=(weights@z.reshape(len(z),-1)).reshape(-1,len(LABELS),len(methods)+1)
        out.append((total[:,:,:-1]/total[:,:,-1:]).mean(1))
    draws=np.concatenate(out)
    stats={}
    for j,m in enumerate(methods):
        point=float(np.mean([v['scores'][m]['score'] for v in by.values()]))
        stats[m]=dict(score=point,ci95=interval(draws[:,j]),diff_ci95=interval(draws[:,methods.index(pivot)]-draws[:,j]))
    print('macro',{k:round(v['score'],5) for k,v in stats.items()})
    save(CAT/(arm+'-scores.json'),dict(primary=pivot,tasks=by,average=stats))
    csvout(CAT/(arm+'-scored.csv'),allrows)
    dictionary_report()
if __name__=='__main__':grade(sys.argv[1])

