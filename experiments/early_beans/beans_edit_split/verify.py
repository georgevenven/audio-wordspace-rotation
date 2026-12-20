"""Check the experiment without the original workspace, models or third-party packages."""
import ast
from bisect import bisect_left, bisect_right
from collections import defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import statistics
import struct
import sys
import unicodedata

ROOT=Path(__file__).resolve().parent
ENC=('perch','song','mel')
ORDER='BJEPLMNX'
if not __debug__:
    raise SystemExit('Please run this script without optimization.')

def obj(p):
    return json.loads((ROOT/p).read_text())

def tab(p):
    with (ROOT/p).open(newline='') as f:
        return list(csv.DictReader(f))

def check_file(p):
    for line in (ROOT/p).read_text().splitlines():
        digest,f=line.split('  ',1)
        assert sha256((ROOT/f).read_bytes()).hexdigest()==digest,f

def check_distances(items):
    refs={}
    for enc in ENC:
        b=(ROOT/f'previous/{enc}_distances.npy').read_bytes()
        assert b[:8]==b'\x93NUMPY\x01\x00'
        start=10+int.from_bytes(b[8:10],'little')
        header=ast.literal_eval(b[10:start].decode('ascii'))
        assert header=={'shape':(608,8),'fortran_order':False,'descr':'<f8'}
        rows=list(struct.iter_unpack('<8d',b[start:]))
        assert len(rows)==608
        refs[enc]=[sorted(x) for x in zip(*rows[480:])]
        for i,r in enumerate(rows[:480]):
            digits=''.join(str(bin_digit(refs[enc][j],x)) for j,x in enumerate(r))
            assert digits==items[i][enc]
    return refs

def bin_digit(sample,x):
    assert len(sample)==128 and math.isfinite(x)
    return min(9,(10*bisect_right(sample,x))//128)

def parse(tag,name,prompt,reply,items,table):
    txt=(ROOT/prompt).read_text()
    groups=txt.split('\nGroup ')[1:]
    assert len(groups)==48 and not re.search(r'perch|songmae|inaturalist|beans_next|[.]wav|log.mel',txt,re.I)
    if name!='direct':
        enc,what=name.split('_')
        keep={'f':'LMNX','t':'BJE','ft':'BJELMNX','all':ORDER}[what]
        assert ''.join(re.findall(r'^([BJEPLMNX]) ',txt,re.M))==keep
    raw=(ROOT/reply).read_text()
    lines=''.join(c for c in raw if unicodedata.category(c)!='Cf').splitlines()
    assert len(lines)==48
    for i,g in enumerate(groups):
        question,*body=g.strip().splitlines()
        assert question.startswith(f'{i+1:02d}  ') and len(body)==10
        assert re.fullmatch(fr'{i+1:02d} [0-9]{{5}} [0-9]{{5}}',lines[i])
        ratings=lines[i][3:].replace(' ','')
        for j,v in enumerate(body):
            z=i*10+j
            h=items[z]
            r=table[z]
            assert h['task'].split('-')[0] in question
            if name=='direct':
                signals=' '.join(map(str,h['direct']))
            else:
                signals=' '.join(key+h[enc][ORDER.index(key)] for key in keep)
            assert v==f'{j+1}  '+signals,(tag,z)
            assert ratings[j]==r[name+'_rating']
            assert int(r[name])==(int(ratings[j])>=5)

def stats(y,values,decisions):
    pos=[v for g,v in zip(y,values) if g]
    neg=sorted(v for g,v in zip(y,values) if not g)
    assert len(pos)>0 and len(neg)>0
    tp=sum(bool(t) and bool(g) for t,g in zip(decisions,y))
    tn=sum(not t and not g for t,g in zip(decisions,y))
    wins=sum(bisect_left(neg,z)+bisect_right(neg,z) for z in pos)
    return dict(n=len(y),tp=tp,tn=tn,hits=tp+tn,accuracy=(tp+tn)/len(y),
                sensitivity=tp/len(pos),specificity=tn/len(neg),balanced=(tp/len(pos)+tn/len(neg))/2,
                auc=wins/(2*len(pos)*len(neg)))

def check_values(s,ref):
    for key,v in s.items():
        if key in ref:
            assert math.isclose(v,ref[key],abs_tol=1.e-12),(key,v,ref[key])

def main_panel(items):
    data=obj('summary.json')
    table=tab('scored.csv')
    blind=tab('blind.csv')
    assert len(blind)==len(items)==len(table)==len({v['path'] for v in table})==480
    assert len({v['species'] for v in table})==data['species']==270
    for i,(h,r,b) in enumerate(zip(items,table,blind)):
        assert all(r[k]==v for k,v in b.items())
        assert all(r[k]==h[k] for k in ('id','path','task'))
        assert r['task']==data['tasks'][i//120]
        assert int(r['gold'])==(r['taxon']==['Aves','Amphibia','Insecta','Mammalia'][i//120])
    batches=obj('batches.json')
    logs=obj('audit.json')
    assert set(logs)==set(batches) and len(batches)==8
    for tag,b in batches.items():
        q=logs[tag]
        assert q['model']=='gpt-6.3-astra' and q['reasoning']=='low' and q['tier']=='default'
        assert q['intact'] and q['request_matches'] and q['reply_matches'] and q['status']=='completed'
        assert q['runs']==q['commands']==1 and q['other_tools']==0 and q['rows']==48
        assert q['command'].endswith('/inputs/'+tag+".txt'")
        assert q['chars']==b['chars']==len((ROOT/f'inputs/{tag}.txt').read_text())
        parse(tag,b['method'],f'inputs/{tag}.txt',f'responses/{tag}.txt',items,table)
    for name in ('perch_all','song_all','direct'):
        parse(name,name,f'previous/{name}_prompt.txt',f'previous/{name}_reply.txt',items,table)
    pair_count=0
    for topic in data['tasks']:
        indices=[i for i,r in enumerate(table) if r['task']==topic]
        hz=lambda i:items[i]['dominant_hz']
        y=[int(table[i]['gold']) for i in indices]
        assert sum(y)==60 and len(y)==120
        pairs=[(i,j) for i in indices for j in indices if table[i]['gold']=='1' and table[j]['gold']=='0'
               and max(hz(i),hz(j))<=2**(1/12)*min(hz(i),hz(j))]
        assert len(pairs)==data['pair_counts'][topic]['pairs']
        pair_count+=len(pairs)
        for name,result in data['methods'].items():
            values=[int(table[i][name+'_rating']) for i in indices]
            votes=[int(table[i][name]) for i in indices]
            measures=stats(y,values,votes)
            score=lambda i:int(table[i][name+'_rating'])
            measures['matched_auc']=statistics.mean((score(i)>score(j))+.5*(score(i)==score(j)) for i,j in pairs)
            check_values(measures,result['by_task'][topic])
    for m,result in data['methods'].items():
        for metric in ['accuracy','sensitivity','specificity','matched_auc','auc']:
            assert math.isclose(result[metric],statistics.mean(x[metric] for x in result['by_task'].values()))
        assert result['hits']==sum(r[m]==r['gold'] for r in table)
    for key,v in data['contrasts'].items():
        a,b=key.split('-vs-')
        change=[int(r[a]==r['gold'])-int(r[b]==r['gold']) for r in table]
        assert v['gain']==change.count(1) and v['loss']==change.count(-1)
        assert math.isclose(v['accuracy']['change'],sum(change)/480,abs_tol=1.e-12)
    for enc in ENC:
        for code,rec in obj('rule_panel.json')[enc].items():
            value=[sum(int(r[enc][ORDER.index(k)]) for k in code) for r in items]
            votes=[(v>=4.5*len(code))==(r['task']=='bird-presence') for v,r in zip(value,table)]
            assert rec['correct']==sum(t==int(r['gold']) for t,r in zip(votes,table))
    extra_diag=obj('same_sum.json')
    for topic,task in extra_diag['by_task'].items():
        buckets=defaultdict(list)
        for f,r in zip(items,table):
            if r['task']==topic:
                buckets[sum(map(int,f['perch'][:2]))].append(r)
        pairs=[(a,b) for bucket in buckets.values() for a in bucket for b in bucket if a['gold']>b['gold']]
        assert len(pairs)==task['n_pairs']
        for k,estimate in task['auc'].items():
            key=k+'_rating'
            val=statistics.mean((a[key]>b[key])+.5*(a[key]==b[key]) for a,b in pairs)
            assert math.isclose(val,estimate)
    for k,result in extra_diag['means'].items():
        assert math.isclose(result['auc'],statistics.mean(t['auc'][k] for t in extra_diag['by_task'].values()))
    print('Matched all 11 input tables, 3840 new and 1440 earlier ratings, four tasks and',pair_count,'matched pairs.')

def extra(refs,items):
    for checks in ['transfer_plan.sha256','transfer_blind.sha256','package.sha256']:
        check_file(checks)
    results=obj('transfer_summary.json')
    table=tab('transfer_blind.csv')
    old={r['path'] for r in items}
    assert len(table)==len({f['digest'] for f in table})==obj('transfer_selection.json')['new']
    assert not old&{f['path'] for f in table}
    for r in table:
        for enc in ENC:
            digits=[bin_digit(refs[enc][j],float(r[enc+'_'+k+'_distance'])) for j,k in enumerate('BJ')]
            assert digits==[int(r[enc+'_B']),int(r[enc+'_J'])]
            assert sum(digits)==int(r[enc+'_score']) and (sum(digits)>=9)==int(r[enc+'_bird'])
    by={r['path']:r for r in table}
    files=tab('transfer_files.csv')
    assert len(files)==len({r['path'] for r in files})
    for name,ref in results['recordings'].items():
        sub=[f for f in files if name=='all' or f['source']==name or name=='unseen_species' and f['unseen_species']=='1']
        y=[f['taxon']=='Aves' for f in sub]
        for enc in ENC:
            z=[int(by[f['path']][enc+'_score']) for f in sub]
            check_values(stats(y,z,[s>=9 for s in z]),ref['methods'][enc])
    qs=tab('transfer_questions.csv')
    assert len(qs)==results['questions']['n']
    for topic in obj('summary.json')['tasks']:
        sub=[r for r in qs if r['task']==topic]
        bird=topic=='bird-presence'
        for enc in ENC:
            scores=[int(by[f['path']][enc+'_score']) for f in sub]
            vote=[int(f[enc]) for f in sub]
            assert vote==[int((s>=9)==bird) for s in scores]
            z=stats([int(f['gold']) for f in sub],[s if bird else -s for s in scores],vote)
            check_values(z,results['question_performance'][enc]['by_task'][topic])
    print('Recomputed two-edit scores, bird detection and task metrics for',len(files),'unique clips and',len(qs),'questions.')

if __name__=='__main__':
    for f in ['locked.sha256','correction.sha256','replies.sha256','blind.sha256','results.sha256']:
        check_file(f)
    items=obj('evidence.json')
    refs=check_distances(items)
    main_panel(items)
    if '--panel-only' not in sys.argv:
        extra(refs,items)
