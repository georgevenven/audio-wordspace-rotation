"""Join blind scene outputs. Establish coverage and hashes before opening any answer key."""
from structure import *
from choices import answers
from narrator import complete
from metrics import *
from beans_next.api.types import DatasetExample
from beans_next.metrics import score_sample,_species_name_match,_parse_species_freq_range_dict
from beans_next.metrics.regression import extract_numeric_value,mean_absolute_error
from beans_next.metrics.captioning import cider_corpus_mean_normalized
from beans_next.post_process.answers import clean_answer
from beans_next.post_process.pipeline import PostProcessResult
sys.path.insert(0,str(OFFICIAL/'scripts'))
from build_t3_results_table import _freq_gt_iou_sample
TEMP=[OVER,REF]+FLIGHT_TASKS
TYPES={PER:('species_count_dict','count_mae'),LIST:('species_set','f1')}
ALL=T3+TEMP+PLAIN+TABLE+[STRUCT]
assert set(ALL)==set(SCENE_TASKS)
def assemble():
    folders=[AT/'measured',AT/'prior',TMP/'glimmer',LAYOUT/'numbers',LAYOUT/'list']
    merged={}
    for folder in folders:
        records=answers(folder)
        merged[folder.name]={k:r['top'] for k,r in records.items()}
    caps=complete(LAYOUT/'captions')
    features=jread(AT/'blind.json')
    times=jread(TMP/'blind.json')
    fixed=jread(LAYOUT/'blind.json')
    predictions={}
    for t in ALL:
        for r in rows(t):
            k=r['id']
            if t in T3:
                z=features[k]
                o={m:z[m] for m in ['rank','perch','birdnet','rule']}
                o['glimmer']=merged['measured'][k]
                if t.endswith('mcq'):o['text']=merged['prior'][k]
                else:o={a:z['names']['ABCDEFG'.index(v)] for a,v in o.items()}
            elif t in TEMP:
                o={m:times[k][m] for m in THRESHOLDS}
                o['glimmer']=merged['glimmer'][k]
            else:
                o={m:fixed[k][m] for m in THRESHOLDS}
                if t in PLAIN:o['glimmer']=merged['numbers'][k]
                elif t in TABLE:o['glimmer']=fixed[k]['choices'][int(merged['list'][k])]
                else:o['glimmer']=caps[k]['text']
            assert k not in predictions
            predictions[k]=o
    assert len(predictions)==sum(len(rows(t)) for t in ALL)
    dest=S/'predictions.json'
    if dest.exists():assert jread(dest)==predictions
    else:save(dest,predictions,True)
    freeze(S/'locked.sha256',[dest]+[p/'answers.sha256' for p in folders+[LAYOUT/'captions']])
    print(len(predictions),'scene rows frozen',flush=True)
    return predictions,features,times

def official(key,pred,gold,family):
    return score_sample(DatasetExample(sample_id=key,labels=gold),
        post=PostProcessResult(segments=[pred],text=pred),raw_predictions=[pred],task_type=family)

def contrasts(values,groups):
    keys=list(values)
    arr=np.column_stack([values[k] for k in keys])
    valid=np.isfinite(arr)
    assert np.all(valid==valid[:,:1]) and valid.any()
    v=arr[valid[:,0]]
    ci=boot_means(v,np.array(groups)[valid[:,0]])
    g=keys.index('glimmer')
    return {key:dict(n=len(arr),scored=len(v),score=float(np.mean(v[:,j])),ci95=interval(ci[:,j]),
        glimmer_minus=float(np.mean(v[:,g]-v[:,j])),diff_ci95=interval(ci[:,g]-ci[:,j])) for j,key in enumerate(keys)}
def grade(t,output,features,times):
    records=rows(t)
    ids=[r['id'] for r in records]
    audios=[stem(r) for r in records]
    columns=list(output[ids[0]])
    preds={m:[output[k][m] for k in ids] for m in columns}
    raw=reference(records)
    gold=raw
    aggregate={}
    if t in T3+TEMP:
        if t.endswith('mcq'):
            gold=letters(records,raw)
            right={k:np.equal(pred,gold) for k,pred in preds.items()}
            for k,pred in preds.items():assert abs(accuracy_official(records,pred,gold)-np.mean(right[k]))<1e-10
        else:
            family='species_name' if t in T3 else 'presence_binary'
            right={k:np.array([official(ident,p,g,family)['top1_accuracy'] for ident,p,g in zip(ids,pred,gold)]) for k,pred in preds.items()}
            if t in T3:
                covered=[any(_species_name_match(n.lower(),g.lower().strip()) for n in features[ident]['names']) for ident,g in zip(ids,gold)]
                aggregate['seven_candidate_recall']=float(np.mean(covered))
                assert np.mean(covered)+1.e-6>=np.mean(right['glimmer'])
            else:
                for k,pred in preds.items():
                    assert all(x.lower().strip() in ['yes','no'] for x in gold)
                    simple=np.equal([p.lower() for p in pred],[g.lower().strip() for g in gold])
                    assert np.array_equal(simple,right[k])
        stats=compare(right,'glimmer',audios)
        metric='accuracy'
        if t==REF:
            origins=np.array([times[k]['origin'] for k in ids])
            aggregate['by_origin']={s:dict(n=int(np.sum(origins==s)),scores={k:float(np.mean(v[origins==s])) for k,v in right.items()}) for s in ['named','flight']}
        if t==OVER:
            ok=np.array(['Question:' not in r['question'] for r in records])
            assert sum(~ok)==1
            aggregate['notes_excluded']={k:float(v[ok].mean()) for k,v in right.items()}
    elif t in PLAIN:
        metric='mae'
        true=[extract_numeric_value(v) for v in raw]
        prednum={k:[extract_numeric_value(v) for v in z] for k,z in preds.items()}
        stats=contrasts({k:np.abs(np.subtract(p,true)) for k,p in prednum.items()},audios)
        for k,p in prednum.items():
            assert abs(mean_absolute_error(p,true)-stats[k]['score'])<1e-9
            stats[k]['coverage']=1.
    elif t in TYPES:
        kind,metric=TYPES[t]
        z={k:[official(ident,p,g,kind) for ident,p,g in zip(ids,pred,gold)] for k,pred in preds.items()}
        stats=contrasts({k:[r.get(metric,np.nan) for r in data] for k,data in z.items()},audios)
        if t==PER:
            for k,data in z.items():
                valid=[r for r in data if r['target_parse_success']]
                stats[k]['coverage']=float(np.mean([r['parse_success'] for r in valid]))
                stats[k]['species_f1']=float(np.mean([r['species_f1'] for r in valid]))
    elif t==BAND:
        metric='band_iou'
        values={k:[_freq_gt_iou_sample(p,g) for p,g in zip(pred,gold)] for k,pred in preds.items()}
        stats=contrasts({k:[np.nan if v is None else v for v in data] for k,data in values.items()},audios)
        aggregate['targets_without_named_band']=sum(not _parse_species_freq_range_dict(g) for g in gold)
        aggregate['prediction_coverage']={k:np.mean([bool(_parse_species_freq_range_dict(s)) for s in v]).item() for k,v in preds.items()}
    else:
        assert t in [ORDERED,STRUCT]
        metric='cider_x100'
        stats={}
        for k,p in preds.items():
            score=cider_corpus_mean_normalized([clean_answer(x) for x in p],gold)
            stats[k]=dict(n=len(p),score=100*float(score),nonempty=sum(bool(v) for v in p))
    csvout(S/'reports'/(t+'.csv'),[dict(id=k,audio=audios[i],gold=gold[i],**output[k]) for i,k in enumerate(ids)])
    item=dict(n=len(ids),files=len(set(audios)),metric=metric,scores=stats,**aggregate)
    save(S/'reports'/(t+'.json'),item)
    print(t,metric,{k:round(v['score'],4) for k,v in stats.items()},flush=True)
    return item

def main():
    (S/'reports').mkdir(exist_ok=True)
    outputs=assemble()
    report={t:grade(t,*outputs) for t in ALL}
    save(S/'scores.json',report)
if __name__=='__main__':main()
