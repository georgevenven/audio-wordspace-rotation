"""Keep the BEANS-Next questions distinct from a new two-recording diagnostic."""
from questions import *
from metrics import csvout,letters,reference,compare,interval,boot_means,accuracy_official
from glimmer import soft
import numpy as np
from scipy.stats import binomtest


def paired_sign(a,b):
    # Exact null mass by convolving the finite two-point laws of the nonzero paired sums.
    d=np.asarray(a,int)-np.asarray(b,int)
    assert d.ndim==1
    value=abs(d.sum());prob=np.array([1.])
    for m in abs(d[d!=0]):
        prob=.5*(np.pad(prob,(2*m,0))+np.pad(prob,(0,2*m)))
    pos=np.arange(len(prob))-len(prob)//2
    assert np.isclose(prob.sum(),1.)
    return float(min(1.,prob[abs(pos)>=value].sum()))


def read():
    four=jread(HOME/'replay.json')
    extra=answers(HOME/'four')
    assert not set(extra)&set(four)
    four.update({k:v['logits'] for k,v in extra.items()})
    two={k:v['logits'] for k,v in answers(HOME/'two').items()}
    save(HOME/'locked.json',dict(four=four,two=two),True)
    freeze(HOME/'locked.sha256',[HOME/'locked.json',HOME/'pairs.sha256',HOME/'four/answers.sha256',
           HOME/'two/answers.sha256',Path(__file__),ROOT/'metrics.py',HOME/'replay.json',HOME/'eligible.json'])
    return four,two


def rows4(data,pairs):
    rows=jread(D/'crow-description.json')
    truth={r['id']:y for r,y in zip(rows,letters(rows,reference(rows)),strict=True)}
    index={r['id']:r for r in rows};table=[]
    for sid,q in enumerate(pairs):
        for k in q['ids']:
            row=dict(pair=sid,id=k,gap=q['gap'],gold=truth[k])
            for m in NAMES:
                v=np.stack([np.roll(soft(data[k+'|'+m+'|'+str(n)]),-n) for n in range(4)])
                vote=v.mean(0)
                y=v.argmax(1)
                row[m]=LETTERS[y[0]]
                row[m+'_four']=LETTERS[vote.argmax()]
                row[m+'_agree']=int(np.all(y==y[0]))
            table.append(row)
    for name in NAMES:
        for suffix in ['', '_four']:
            chosen=[r[name+suffix] for r in table]
            accuracy_official([index[r['id']] for r in table],chosen,[r['gold'] for r in table])
    assert sum(r['gold']==r['neural'] for r in table)==106
    return table


def four_summary(rows):
    groups=[r['pair'] for r in rows]
    assert len(rows)==2*len(set(groups))
    result=dict(n=len(rows),pairs=len(set(groups)),same_all_orders={k:float(np.mean([r[k+'_agree'] for r in rows])) for k in NAMES})
    for suffix,key in [('', 'original'),('_four','rotations')]:
        hits={m:np.array([r['gold']==r[m+suffix] for r in rows]) for m in NAMES}
        scores=compare(hits,'neural',groups)
        sums={k:v.reshape(-1,2).sum(1) for k,v in hits.items()}
        for k in NAMES:
            scores[k]['pair_sign_p']=paired_sign(sums['neural'],sums[k])
        result[key]=scores
        print('4-way',len(rows),key,{k:v['right'] for k,v in scores.items()},
              'vs same timing, paired CI',np.round(scores['swap']['diff_ci95'],3),scores['swap']['pair_sign_p'])
    return result


def rows2(data,pairs):
    table=[]
    for sid in jread(HOME/'eligible.json'):
        q=pairs[sid]
        row=dict(pair=sid,first=q['ids'][0],second=q['ids'][1],gap=q['gap'])
        for name in TWO:
            z=np.array([[data[k+'|'+name+'|'+str(n)] for n in range(2)] for k in q['ids']])
            d=(z[:,:,0]-z[:,:,1])@np.array([.5,-.5])
            row[name+'_left']=float(d[0])
            row[name+'_right']=float(d[1])
            row[name+'_delta']=float(d[0]-d[1])
        table.append(row)
    assert len(table)==len(data)//(4*len(TWO))
    return table


def assigned(x):
    return (x>0).astype(float)+.5*(x==0)


def two_summary(rows):
    outcomes={}
    p={}
    for name in TWO:
        v=np.array([[r[name+suffix] for suffix in ['_left','_right','_delta']] for r in rows])
        left,right,d=v.T
        p[name]=assigned(d)
        ties=int((d==0).sum())
        denom=len(rows)-ties
        wins=int((d>0).sum())
        outcomes[name]=dict(wins=wins,ties=ties,n=len(rows),accuracy=float(p[name].mean()),
            individual_accuracy=float(.5*(assigned(left)+assigned(-right)).mean()),
            both_strictly_correct=float(((left>0)&(right<0)).mean()),
            exact_two_sided=binomtest(wins,denom,.5).pvalue if denom else 1.)
    boot=boot_means(np.column_stack([p[m] for m in TWO]))
    for j,name in enumerate(TWO):
        outcomes[name]['ci95']=interval(boot[:,j])
        outcomes[name]['neural_advantage']=float(np.mean(p['neural']-p[name]))
        outcomes[name]['neural_advantage_ci95']=interval(boot[:,0]-boot[:,j])
    print('2-way',len(rows),'matching',{m:round(v['accuracy'],3) for m,v in outcomes.items()})
    return outcomes


def main():
    check(HOME/'pairs.sha256')
    for method in ['four','two']:check(HOME/method/'inputs.sha256')
    four,two=read()
    pairs=jread(HOME/'pairs.json')
    a,b=rows4(four,pairs),rows2(two,pairs)
    info={}
    for label,table,score in [('four',a,four_summary),('two',b,two_summary)]:
        info[label]=dict(all=score(table),close=score([r for r in table if r['gap']<=25]))
        csvout(HOME/(label+'.csv'),table)
    save(HOME/'scores.json',info)
    freeze(HOME/'scores.sha256',[HOME/'scores.json',HOME/'four.csv',HOME/'two.csv',HOME/'locked.sha256'])


if __name__=='__main__':main()
