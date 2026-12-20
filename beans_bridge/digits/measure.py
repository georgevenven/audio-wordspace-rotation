"""Measure response sensitivity without choosing a new classifier on the benchmark."""
from tests import *
from choices import answers
from metrics import compare,csvout
import csv


def summarize(rows):
    values={m:np.array([r[m] for r in rows]) for m in FORMATS}
    out=dict(n=len(rows))
    for name in ['winner','truth']:
        key=np.array([r[name] for r in rows])
        if (key==-1).any():continue
        correct={tag:z==key for tag,z in values.items()}
        out[name]=compare(correct,'signed',[r['group'] for r in rows])
    for mode,y in values.items():
        t=np.array([r[mode+'_tokens'] for r in rows])
        item=dict(agreement_printed=int(sum(r[mode]==r[mode+'_printed'] for r in rows)),
                  ties=sum(r[mode+'_tie'] for r in rows),median_tokens=float(np.median(t)),
                  counts=np.bincount(y,minlength=4).tolist())
        if rows[0]['domain']=='synthetic':
            assert len(rows)%4==0
            normalized=(y.reshape(-1,4)-np.arange(4))%4
            item['all_cyclic']=int(np.all(normalized==normalized[:,0,None],axis=1).sum())
            correct=(y==[r['winner'] for r in rows]).reshape(-1,4)
            item['all_correct']=int(correct.all(axis=1).sum())
        if mode in ('signed','positive') and rows[0]['domain']!='synthetic':
            item['same_as_cache']=int(sum(r[mode]==r[mode+'_cached'] for r in rows))
        out[mode]=item
    print(len(rows),{k:round(v['score'],4) for k,v in out['winner'].items()})
    return out


def main():
    check(BASE/'scores.sha256')
    gold={r['id']:r for r in csv.DictReader((BASE/'scored.csv').open())}
    trials=jread(FOLDER/'trials.json')
    res=answers(FOLDER/'jobs')
    rows=[]
    for k,config in trials.items():
        g=config['domain']
        natural=g!='synthetic'
        group=gold[k]['group'] if natural else k.split('-')[0]
        y=int(gold[k]['truth']) if natural else -1
        r=dict(id=k,domain=g,group=group,truth=y,winner=config['winner'],nlarge=config['nlarge'])
        if natural:assert r['winner']==int(gold[k]['nearest'])
        for mode,job in config['arms'].items():
            obs=res.pop(job['key'])
            r[mode]=ABC.index(obs['top'])
            if mode in ('signed','positive'):
                r[mode+'_cached']=int(gold[k][mode]) if natural else -1
            for name,key in [('printed','top'),('tie','tied'),('tokens','tokens')]:r[mode+'_'+name]=job[key]
        rows.append(r)
    assert not res
    out={}
    for name in ['paper','zebra','synthetic']:
        if name=='paper':items=[r for r in rows if r['domain'] not in ['zebra','synthetic']]
        else:items=[r for r in rows if r['domain']==name]
        print(name,len(items))
        out[name]=summarize(items)
        for n in sorted({r['nlarge'] for r in items}):
            sample=[r for r in items if r['nlarge']==n]
            if len(sample)>=8:out[name+str(n)]=summarize(sample)
    save(FOLDER/'scores.json',out);csvout(FOLDER/'scored.csv',rows)
    freeze(FOLDER/'scores.sha256',[FOLDER/'scores.json',FOLDER/'scored.csv',BASE/'scores.sha256',
          FOLDER/'jobs/answers.sha256',ROOT/'metrics.py',Path(__file__)])


if __name__=='__main__':main()
