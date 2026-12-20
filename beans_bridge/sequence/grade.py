"""Use the exact same metrics for the graded scale and original letter binding."""
from consolidate import *
from metrics import *
sys.path.insert(0,str(T))
from score import detection_metrics,TARGETS
def score_all(dataset,pivot='soft'):
    report={};table=[]
    for name,t in TASKS.items():
        records=jread(D/(t+'.json'))
        x=dataset[name];det=name in DETECT
        assert set(x)=={r['id'] for r in records}
        valid=set(LETTERS[:DETECT.get(name,4)])
        cols=list(next(iter(x.values()))['pred'])
        pred={k:[x[r['id']]['pred'][k] for r in records] for k in cols}
        assert all(all((det and v=='-') or (set(v)<=valid and (det or len(v)==1)) for v in z) for z in pred.values())
        gold=[]
        for s in reference(records):
            ans=parse_choice_set(s,multiple=det)
            assert ans is not None and (det or len(ans)==1)
            z=''.join(sorted(ans)).upper() or '-'
            assert z=='-' or set(z)<=valid
            gold.append(z)
        groups=[Path(r['paths'][-1]).stem for r in records]
        same=np.array([r['paths'][-1] in r['paths'][:-1] for r in records])
        status=dict(n=len(records),unique_queries=len(set(groups)),duplicate_count=int(same.sum()),
                    metric='macro_f1' if det else 'accuracy',published=TARGETS.get(name))
        if det:
            assert pivot=='soft'
            result=detection_metrics(name,gold,pred,groups)
        else:
            hits={k:np.equal(v,gold) for k,v in pred.items()}
            result=compare(hits,pivot,groups)
            for k,v in pred.items():
                m=accuracy([LETTERS.index(z) for z in v],[LETTERS.index(z) for z in gold])
                assert abs(m-result[k]['score'])<1e-10
            if same.any():
                status['excluding_duplicates']=compare({k:v[~same] for k,v in hits.items()},pivot,np.asarray(groups)[~same])
        if 'rotations' in next(iter(x.values())):
            status['all_rotations_equal']=float(np.mean([len(set(v['rotations']))==1 for v in x.values()]))
            status['order_agreement']=float(np.mean([z==v['rotations'][0] for v in x.values() for z in v['rotations'][1:]]))
        status['scores']=result
        report[name]=status
        for i,r in enumerate(records):
            table.append(dict(task=name,id=r['id'],audio=groups[i],duplicate=int(same[i]),gold=gold[i],**{k:v[i] for k,v in pred.items()}))
        print(name,len(records),{k:round(m['score'],4) for k,m in result.items()})
    return report,table
def main():
    rows=build()
    check(EXTRA/'blind.sha256');check(EXTRA/'arithmetic.sha256')
    saved=jread(EXTRA/'arithmetic.json')
    for name,v in saved.items():
        for k,methods in v.items():assert methods.items()<=rows[name][k]['pred'].items()
    report,table=score_all(rows)
    save(EXTRA/'scores.json',report);csvout(EXTRA/'scored.csv',table)
if __name__=='__main__':main()

