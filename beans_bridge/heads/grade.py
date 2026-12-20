"""Matched, within-query estimates for the two last-token interventions."""
from experiment import *
from metrics import boot_means,interval,csvout
import csv

NATURAL=['crow','otter','unseen','zebra']
LABELS=['original','donor','selected','four','matched','mass','random','full']
GROUPS=['selected','matched','mass','random']

def outcomes():
    check(ROOT/'span/beans-scores.sha256')
    score={}
    for st in ['tokens','gaussian']:
        for i,(_,y) in enumerate(artificial(st)):
            score[st,str(i)]=dict(truth=y,nearest=y,group=st+'-'+str(i),duplicate=0)
    with (ROOT/'span/beans-scored.csv').open() as f:
        for x in csv.DictReader(f):
            score[x['domain'],x['id']]=dict(truth=int(x['truth']),nearest=int(x['nearest']),
                group=x['group'],duplicate=int(x['duplicate']))
    for name,k,x,p in animal_stream():
        row=score[name,k]
        similarities=p[:4].astype('d')@p[-1].astype('d')
        assert np.argmax(similarities)==row['nearest']
        row['sim']=similarities
    return score

def swing(x,i,j):
    return float(x[j]-x[i])
def vs_rest(x,i):return float(x[i]-np.delete(x,i).mean())
def changes(x,nearest,gold):
    values={}
    for name in LABELS:
        z=x[name]
        values[name+'_contrast']=swing(z,nearest,(nearest+1)%4)-swing(x['original'],nearest,(nearest+1)%4)
        values[name+'_contrast_truth']=swing(z,gold,(gold+1)%4)-swing(x['original'],gold,(gold+1)%4)
        values[name+'_new']=float(np.argmax(z)==(nearest+1)%4)
        values[name+'_old']=float(np.argmax(z)==nearest)
        values[name+'_new_truth']=float(np.argmax(z)==(gold+1)%4)
        values[name+'_old_truth']=float(np.argmax(z)==gold)
    for tag in ['matched','mass','random']:
        for suffix in ['contrast','contrast_truth','new','old']:
            values['selected_over_'+tag+'_'+suffix]=values['selected_'+suffix]-values[tag+'_'+suffix]
    return values

def swaps(items,original,n,sim):
    assert [r['pair'] for r in items]==[list(p) for p in combinations(range(4),2)]
    s={}
    for tag in ['selected','matched','mass','donor']:
        effect=[];nearest=[];drop=[];got=[]
        for item in items:
            a,b=item['pair']
            if sim[a]<sim[b]:a,b=b,a
            y=np.asarray(item[tag])
            diff=swing(y,a,b)-swing(original,a,b)
            effect.append(diff)
            drop.append(original[n]-y[n])
            nearest.append(n==a or n==b)
            got.append(float(diff>0)+.5*float(diff==0))
        on=np.array(nearest)
        assert on.sum()==3
        for feature,vals in [('swap',effect),('lost',drop),('oriented',got)]:
            v=np.array(vals)
            s[tag+'_'+feature]=float(v.mean())
            s[tag+'_'+feature+'_near']=float(v[on].mean())
            s[tag+'_'+feature+'_other']=float(v[~on].mean())
            s[tag+'_'+feature+'_delta']=float(v[on].mean()-v[~on].mean())
    for other in ['matched','mass']:
        for kind in ['swap','lost_delta','oriented','swap_near','swap_delta']:
            s['over_'+other+'_'+kind]=s['selected_'+kind]-s[other+'_'+kind]
    return s

def readouts(item,ref):
    n=ref['nearest'];gold=ref['truth']
    x={k:np.asarray(v) for k,v in item['scores'].items()}
    frame=changes(x,n,gold)
    # Readouts are internal diagnostics. They were not used for the external task metrics.
    for original in ['original','center']:
        if original not in item['mass']:continue
        for tag,a in item['mass'][original].items():
            for location,m in [('keys',a[:4]),('letters',a[4:])]:
                prefix='_'.join([original,tag,location,''])
                frame[prefix+'nearest']=float(int(np.argmax(m))==n)
                frame[prefix+'truth']=float(int(np.argmax(m))==gold)
                frame[prefix+'mass']=sum(m)/(4 if tag=='four' else 16)
                frame[prefix+'advantage']=vs_rest(np.array(m),n)/(4 if tag=='four' else 16)
    if 'center' in x:
        frame.update(swaps(item['swaps'],x['original'],n,ref['sim']))
        for name in ['center','original',*['add_'+h for h in GROUPS],*['remove_'+h for h in GROUPS]]:
            p=x[name]
            frame[name+'_margin']=vs_rest(p,n)
            frame[name+'_nearest']=float(np.argmax(p)==n)
            frame[name+'_truth']=float(np.argmax(p)==gold)
        for suffix in ('margin','nearest','truth'):
            for tag in GROUPS:
                frame['add_'+tag+'_gain_'+suffix]=frame['add_'+tag+'_'+suffix]-frame['center_'+suffix]
                frame['remove_'+tag+'_drop_'+suffix]=frame['original_'+suffix]-frame['remove_'+tag+'_'+suffix]
            frame['projection_gain_'+suffix]=frame['original_'+suffix]-frame['center_'+suffix]
            for other in ('mass','matched','random'):
                for a,pivot in [('add_','_gain_'),('remove_','_drop_')]:
                    frame[a+'over_'+other+'_'+suffix]=frame[a+'selected'+pivot+suffix]-frame[a+other+pivot+suffix]
    return frame

def summarize(rows):
    assert rows
    order=list(rows[0]['values'])
    assert all(list(r['values'])==order for r in rows)
    data=np.array([[r['values'][k] for k in order] for r in rows],float)
    groups=[r['group'] for r in rows]
    assert np.isfinite(data).all()
    means=data.mean(axis=0)
    # Use identical bootstrap draws for every effect. Keep memory bounded for wide tables.
    ret={}
    for i in range(0,len(order),48):
        b=boot_means(data[:,i:i+48],groups,seed=436087)
        bands=np.quantile(b,[.025,.975],axis=0)
        for j,k in enumerate(order[i:i+48]):
            ret[k]=dict(mean=float(means[i+j]),ci95=bands[:,j].tolist())
    return dict(n=len(rows),queries=len(set(groups)),readouts=ret)

def checks(d):
    q=[a for a in d if 'attention_check' in a]
    natural=[a for a in d if 'swaps' in a]
    count=sum(len(a['scores'])+int('self_check' in a)+4*len(a.get('swaps',[])) for a in d)
    return dict(rows=len(d),passes=count,base_reconstructions=len(q),full_max=max(a['full_check'] for a in d),
        self_max=max(a['self_check'] for a in q),attention_max=max(a['attention_check']['relative'] for a in q),
        attention_worst_layer=max(a['attention_check']['worst_layer'] for a in q),
        parity_max=max(a[k+'_parity']['max_logit'] for a in natural for k in ['center','projected']),
        same_top=sum(a[k+'_parity']['same_top'] for a in natural for k in ['center','projected']),
        original_checks=2*len(natural))

def main():
    plan();check(F/'locked.sha256')
    d=read_existing(F/'outputs.jsonl')
    y=outcomes();assert set(d)==set(y)
    frames=[]
    for k,r in d.items():
        row={a:b for a,b in y[k].items() if a!='sim'}
        frames.append(dict(domain=k[0],id=k[1],**row,values=readouts(r,y[k])))
    pooled=[r for r in frames if r['domain'] in NATURAL[:3]]
    sets={name:[r for r in frames if r['domain']==name] for name in ['tokens','gaussian',*NATURAL]}
    sets.update(paper=pooled,no_exact=[r for r in pooled if not r['duplicate']],
        nearest_right=[r for r in pooled if r['truth']==r['nearest']],nearest_wrong=[r for r in pooled if r['truth']!=r['nearest']])
    assert [len(sets[k]) for k in ['paper','no_exact','nearest_right']]==[600,598,417]
    stats=dict(checks=checks(d.values()),groups={})
    print(stats['checks'],flush=True)
    for name,rows in sets.items():
        out=summarize(rows)
        stats['groups'][name]=out
        preview=['donor_contrast','selected_contrast','matched_contrast','mass_contrast','random_contrast',
                 'selected_over_matched_contrast','selected_new','mass_new','selected_lost_delta',
                 'original_selected_letters_nearest','center_selected_letters_nearest',
                 'add_selected_gain_nearest','add_mass_gain_nearest']
        print(name,len(rows),{k:round(out['readouts'][k]['mean'],4) for k in preview if k in out['readouts']},flush=True)
    csvs=[]
    for name,items in [('simulations',frames[:256]),('animals',frames[256:])]:
        dest=F/(name+'.csv')
        rows=[{**{a:b for a,b in r.items() if a!='values'},**r['values']} for r in items]
        csvout(dest,rows);csvs.append(dest)
    save(F/'scores.json',stats)
    freeze(F/'scores.sha256',[F/'scores.json',F/'locked.sha256',ROOT/'span/beans-scores.sha256',ROOT/'metrics.py',*csvs])

if __name__=='__main__':main()
