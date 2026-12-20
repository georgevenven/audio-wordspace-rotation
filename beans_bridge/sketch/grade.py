"""Compare acoustics, timing, texture, the synthetic dictionary lookup and negative controls."""
from listen import *
from representation import TIMING
from translate import STUDIES
from metrics import *
PUBLISHED={'crow':.275,'other':.979}
def direct(row):
    data={}
    for view in VIEWS:
        for group,k,x,wrong in episodes(view):
            record=data.setdefault((group,k),{})
            for tag,v in [('',x),('_timing',x[:,-TIMING:]),('_texture',x[:,:-TIMING])]:
                z=unit(v)
                record[view+tag]=int(np.argmax(z[:4]@z[-1]))
            record[view+'_mismatch']=int(np.argmax(x[:4]@wrong))
            record[view+'_cycle']=(record[view]+1)%4
            record[view+'_centered']=int(np.argmax(independent(x,'centered')[:4]@independent(x,'centered')[-1]))
    for (domain,k),p in data.items():
        trials=[row[domain,k,cond] for cond in RUNS]
        p['glimmer']=int(np.mean([soft(r['logits']) for r in trials[:3]],axis=0).argmax())
        for cond,r in zip(RUNS,trials,strict=True):p['glimmer_'+cond]=int(np.argmax(r['logits']))
    return data

def main():
    check(K/'answers.sha256');check(K/'inputs.sha256');check_inputs()
    data=direct(recorded());report={};lines=[]
    for domain,t in STUDIES.items():
        rows=jread(D/(t+'.json'))
        truth=letters(rows,reference(rows))
        query=[Path(r['paths'][0]).stem for r in rows]
        items=[data[domain,r['id']] for r in rows]
        pred={k:[CODES[y[k]] for y in items] for k in items[0]}
        correct={k:np.equal(v,truth) for k,v in pred.items()}
        scores=compare(correct,'song',query)
        for k,v in pred.items():
            assert abs(accuracy_official(rows,v,truth)-scores[k]['score'])<1.e-8
        report[domain]=dict(n=len(rows),unique=len(set(query)),published=PUBLISHED.get(domain),
            scores=scores,counts={k:dict(Counter(v)) for k,v in pred.items()},
            glimmer_vs_wrong=compare({k:correct[k] for k in ['glimmer_s100','glimmer_broken']},
                                    'glimmer_s100',query)['glimmer_broken'])
        for i,r in enumerate(rows):
            lines.append(dict(task=domain,id=r['id'],query=query[i],gold=truth[i],**{k:z[i] for k,z in pred.items()}))
        print(domain,{k:round(v['score'],3) for k,v in scores.items()})
    save(K/'scores.json',report);csvout(K/'scored.csv',lines)
    freeze(K/'scores.sha256',[K/'scores.json',K/'scored.csv',K/'answers.sha256',ROOT/'metrics.py'])
if __name__=='__main__':
    if 'prepare' in sys.argv:
        freeze(K/'readout.sha256',[K/'natural.sha256',K/'synthetic-test.json',Path(__file__),K/'listen.py'])
    else:main()
