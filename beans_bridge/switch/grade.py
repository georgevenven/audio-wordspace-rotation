"""A word is a repeated observation. Resample complete, anonymous groups, including all crossings."""
from play import *
from metrics import interval,boot_means,csvout

def summary(rows,fields):
    keys=[r['group'] for r in rows]
    x=np.array([[r[k] for k in fields] for r in rows],float)
    b=boot_means(x,keys,seed=321753)
    return dict(n=len(rows),groups=len(set(keys)),rates={
        k:dict(mean=float(x[:,i].mean()),ci95=interval(b[:,i])) for i,k in enumerate(fields)})
def singles(raw,truth,geom):
    q=[]
    for k,v in truth.items():
        y=WORDS.index(v['word'])
        rec={id:raw['human',k,id] for id in SINGLE}
        assert {a['slots'][0] for a in rec.values()}=={geom[k]['slot_sha']}
        vals=[rec[m]['choice'] for m in SINGLE]
        echoes,cat,sign=[int(x==t) for t,x in zip([y,y//2,y%2],vals,strict=True)]
        r=dict(key=k,group=v['group'],sha=v['sha'],word=v['word'],answer=WORDS[vals[0]],domain=DOMAIN[vals[1]],polarity=POLARITY[vals[2]],
            echo_right=echoes,category_right=cat,sign_right=sign,all_three=echoes*cat*sign)
        for t in ('plain','polar'):
            r[t]=int(int(np.argmax(geom[k][t]))==y)
        q.append(r)
    fields=['echo_right','category_right','sign_right','all_three','plain','polar']
    summary_table={a:summary(sub,fields) for a,sub in [('full',q),('distinct',list({r['sha']:r for r in q}.values()))]+
        [(w,[r for r in q if r['word']==w]) for w in WORDS]}
    return q,summary_table

def panel(raw,geom,words,truth):
    records=[]
    for k,(a,b) in jread(HERE/'pairings.json').items():
        info=truth[k]
        assert words[a]['group']==words[b]['group']==info['group']
        request=WORDS.index(words[a]['word'])-2
        reply=WORDS.index(words[b]['word'])
        assert request==info['request'] and reply==info['reply']
        item=dict(**info,key=k,request_id=a,reply_id=b)
        keep=[geom[a]['slot_sha'],geom[b]['slot_sha']]
        for invert,rule in enumerate(PAIR):
            gold=request^reply^invert
            item[rule+'_target']=gold
            item[rule+'_direct']=raw['literal',request+2,reply,rule]['choice']
            for arm in ARMS:
                r=raw['cross',k,arm,rule]
                item[rule+'_'+arm]=r['choice']
                assert r['slots']==raw['cross',k,arm,'normal']['slots']
                if arm=='mapped':assert r['slots']==keep
            for t in ['plain','polar']:
                i=int(np.argmax(geom[a][t]));j=int(np.argmax(geom[b][t]))
                item[rule+'_'+t+'_literal']=raw['literal',i,j,rule]['choice']
                item[rule+'_'+t+'_strict']=(i-2)^j^invert if i>=2 and j<2 else -1
                item[rule+'_'+t+'_known_roles']=int(np.argmax(geom[a][t][2:]))^int(np.argmax(geom[b][t][:2]))^invert
        records.append(item)
    return records

COMPS=[*ARMS,'direct',*[a+'_'+b for a in ['plain','polar'] for b in ['literal','strict','known_roles']]]
def effects(records):
    full=[]
    for r in records:
        d={'group':r['group']}
        for label in COMPS:
            first=r['normal_'+label];second=r['inverse_'+label]
            a=int(first==r['normal_target']);b=int(second==r['inverse_target'])
            opposite=int(first>=0 and second==(first^1))
            d[label+'_right']=a
            d[label+'_inverse']=b
            d[label+'_both']=a*b
            d[label+'_switch']=opposite
        d['flip_opposite']=int(r['normal_flip']==(r['normal_mapped']^1))
        d['flip_target']=int(r['normal_flip']==r['inverse_target'])
        for other in ['no_reply','no_request','corrupt','plain_literal','polar_literal','plain_known_roles','polar_known_roles','direct']:
            d['over_'+other]=d['mapped_right']-d[other+'_right']
            d['both_over_'+other]=d['mapped_both']-d[other+'_both']
        full.append(d)
    paired=[]
    groupings={}
    for r in records:
        groupings.setdefault((r['group'],r['block'],r['request']),{})[r['reply']]=r
    for (group,b,i),z in groupings.items():
        assert set(z)=={0,1}
        d=dict(group=group)
        for name in COMPS:
            a,c=z[0]['normal_'+name],z[1]['normal_'+name]
            b,u=z[0]['inverse_'+name],z[1]['inverse_'+name]
            d[name+'_reply_flip']=int(a>=0 and c==(a^1))
            d[name+'_invariant_both_flips']=int(a>=0 and a==u)
            d[name+'_request_correct']=int(a==i and c==(i^1))
            d[name+'_joint_correct']=int(a==u==i and b==c==(i^1))
        paired.append(d)
    return dict(trials=summary(full,list(full[0])[1:]),requests=summary(paired,list(paired[0])[1:]))

def main():
    lock();check(HERE/'answers.sha256')
    raw=done()
    truth=jread(HERE/'truth.json');geom=jread(HERE/'geometry.json')
    metrics={}
    for i,name in enumerate(SINGLE):
        expected=[[v,v//2,v%2][i] for v in range(6)]
        got=[raw['token',j,name]['choice'] for j in range(6)]
        metrics[name]=dict(input_order=WORDS,target=expected,choices=got,correct=sum(a==b for a,b in zip(got,expected)))
    one,summary_table=singles(raw,truth,geom)
    pairs=panel(raw,geom,truth,jread(HERE/'pair-truth.json'))
    first=[r for r in pairs if r['block']==0]
    assert len(first)==496 and len(pairs)==1512
    for trial in [first,pairs]:
        assert Counter(r['normal_target'] for r in trial)=={k:len(trial)//4 for k in range(4)}
        for col,limit in [('request_id',.5),('reply_id',.25)]:
            groups=defaultdict(Counter)
            for r in trial:groups[r[col]][r['normal_target']]+=1
            assert sum(max(c.values()) for c in groups.values())==round(limit*len(trial))
        assert len(set(truth[r['request_id']]['sha'] for r in trial))==len(trial)//2
        assert len(set(truth[r['reply_id']]['sha'] for r in trial))==len(trial)//4
    final=dict(literal=metrics,single=summary_table,primary=effects(first),complete=effects(pairs))
    save(HERE/'scores.json',final)
    csvout(HERE/'single.csv',one);csvout(HERE/'pairs.csv',pairs)
    freeze(HERE/'scores.sha256',[HERE/'scores.json',HERE/'single.csv',HERE/'pairs.csv',HERE/'answers.sha256',ROOT/'metrics.py'])
    print('singles', {k:round(v['mean'],4) for k,v in summary_table['full']['rates'].items()})
    for label in ['primary','complete']:
        for group in ['trials','requests']:
            stats=final[label][group]
            print(label,group,stats['n'],{k:round(v['mean'],4) for k,v in stats['rates'].items()
                if k.startswith('mapped_') or k.endswith('_right') or k=='flip_opposite'})
if __name__=='__main__':main()
