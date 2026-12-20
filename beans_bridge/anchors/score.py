"""Separate official absolute regression from the derived within-split comparison experiment."""
from triads import *
from metrics import compare,boot_means,interval,csvout,reference as targets
from beans_next.metrics.regression import extract_numeric_value,mean_absolute_error
from scipy.stats import spearmanr
def three_ranks(x):
    order=np.argsort(x,kind='stable')
    assert len(order)==3
    return dict(highest=int(order[2]),lowest=int(order[0]),middle=int(order[1]))
def speech(y):
    return LABELS3.index(y['top'])
def evaluate(t,answers,readings,info,triples):
    rows=jread(D/(t+'.json'));raw=targets(rows)
    gold=np.array([extract_numeric_value(s,unit='Hz') for s in raw],float)
    assert np.isfinite(gold).all()
    true={r['id']:v for r,v in zip(rows,gold)}
    files=[Path(r['paths'][0]).stem for r in rows]
    freq={k:true[q] for k,q in info['representative'].items()}
    assert len(files)==info['rows']
    assert set(files)==freq.keys() and len(set(files))==len(info['representative'])
    models=['mixed','pure','harmonic','missing','untrimmed','median']
    z=[]
    for f in files:
        x=readings[f]
        z.append([x[k]['estimate'] for k in models[:4]]+[x['mixed'][k] for k in models[4:]])
    z=(np.rint(np.array(z)/10)*10).astype(int)
    ae=np.abs(z-gold[:,None])
    samples=boot_means(ae,files)
    regression={}
    for j,k in enumerate(models):
        value=mean_absolute_error(z[:,j].tolist(),gold.tolist())
        assert abs(ae[:,j].mean()-value)<1.e-8
        regression[k]=dict(score=float(value),median_error=float(np.median(ae[:,j])),n=len(rows),coverage=1.,
             ci95=interval(samples[:,j]),rank_rho=float(spearmanr(z[:,j],gold).statistic))
    print(t,'Hz MAE',{k:round(v['score'],1) for k,v in regression.items()})
    estimates=[dict(task=t,id=r['id'],audio=files[i],gold=gold[i],**dict(zip(models,z[i].tolist()))) for i,r in enumerate(rows)]
    triad_rows=[]
    counter=[]
    for i,row in enumerate(triples):
        clips=row['clips'];assert clips==info['triples'][i]
        y=np.array([freq[f] for f in clips])
        valid=len(set(y))==3
        correct=three_ranks(y)
        size=np.array(row['size'])
        fixed={'word_rule':(size@GRID).mean(1),
               'hard_rule':GRID[size.argmax(2)].mean(1),
               'hz_rule':np.asarray(row['hz']).mean(1),
               'pure_rule':np.asarray(row['pure_hz']).mean(1),
               'direct':[readings[k]['mixed']['estimate'] for k in clips]}
        rules={k:three_ranks(v) for k,v in fixed.items()}
        lm={m:{q:speech(answers[t,i,m,q]) for q in TASKS3} for m in MODES}
        lm['flat']={q:speech(answers['flat',-1,'flat',q]) for q in TASKS3}
        if valid:
            counter.append(dict(i=i,consistent=len(set(lm['size'].values()))==3,
                all_correct=lm['size']==correct,
                reversed_both=lm['size']['highest']==lm['reversed']['lowest'] and lm['size']['lowest']==lm['reversed']['highest'],
                preserved_middle=lm['size']['middle']==lm['reversed']['middle'],
                always_rotated=all((lm['rotate'][q]-lm['size'][q])%3==1 for q in TASKS3)))
        for q in TASKS3:
            other={'highest':'lowest','lowest':'highest','middle':'middle'}[q]
            obs={k:r[q] for k,r in lm.items()}
            # Compare to the proper counterfactual targets after reversing the physical scale and rotating the clips.
            obs.update(wrong_dictionary=obs['reversed'],reversed=lm['reversed'][other],
                wrong_rows=obs['rotate'],rotate=(obs['rotate']-1)%3)
            triad_rows.append(dict(task=t,triple=i,query=q,valid=int(valid),gold=correct[q] if valid else -1,
                a_hz=y[0],b_hz=y[1],c_hz=y[2],**obs,**{k:r[q] for k,r in rules.items()}))
    report={}
    for part in TASKS3+['extremes','mean']:
        keep=[r for r in triad_rows if r['valid'] and (r['query']==part or part=='mean' or (part=='extremes' and r['query']!='middle'))]
        assert keep
        keys=list(keep[0])[8:]
        hit={k:np.array([r[k]==r['gold'] for r in keep]) for k in keys}
        stats=compare(hit,'size',[r['triple'] for r in keep])
        info2=dict(n=len(keep),scores=stats,truth_histogram=dict(Counter(r['gold'] for r in keep)),
             rotation_agreement=np.mean([r['rotate']==r['size'] for r in keep]).item(),
             reversal_agreement=np.mean([r['reversed']==r['size'] for r in keep]).item())
        report[part]=info2
        print(t,part,len(keep),{k:round(v['score'],4) for k,v in stats.items()})
    behavior={k:float(np.mean([z[k] for z in counter])) for k in list(counter[0])[1:]}
    summary=dict(regression=regression,triples=len(triples),tied=len(triples)-len(counter),valid=len(counter),
          ungrouped=len(info['leftover']),duplicate_recording_rows=len(files)-len(freq),
          conflicting_duplicate_rows=sum(int(freq[f]!=gold[j]) for j,f in enumerate(files)),
          questions=report,behavior=behavior)
    print(t,'consistency',behavior)
    return summary,estimates,triad_rows
def main():
    for lock in ['answers','vocabulary','embeddings','readings','triads']:check(A/(lock+'.sha256'))
    answers=verify()
    readings=jread(A/'readings.json')
    data=jread(A/'triads.json')
    triples=jread(A/'embeddings.json')
    report={};refs=[];scores=[]
    for t in F0:
        v,r,s=evaluate(t,answers,readings,data[t],triples[t])
        report[t]=v;refs+=r;scores+=s
    save(A/'scores.json',report)
    csvout(A/'regression.csv',refs);csvout(A/'triples.csv',scores)
if __name__=='__main__':main()

