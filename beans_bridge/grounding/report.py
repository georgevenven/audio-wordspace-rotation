"""Evaluate new questions against the same references and previous country prompts."""
from ask_meaning import *
from passport import grade as paired
from metrics import compare, csvout
import csv


def group_values(table,ids,q,field='answer'):
    if q=='all':
        return np.all([group_values(table,ids,sub,field) for sub in SUBJECTS],axis=0)
    return np.array([table[i][q][field]==table[i]['truth'] for i in ids])


def report(episodes,answers,base):
    result={}
    rows={}
    for c,domain in itertools.product(CONDITIONS,['random']+ARMS):
        stream=base if domain=='random' else answers
        pos='user' if domain=='random' else domain
        rows[domain,c]=[paired.stack(stream,r['domain'],r['id'],c,pos,r['group'],int(r['truth']),int(r['nearest']))
                        for r in episodes]
    main=[i for i,e in enumerate(episodes) if e['domain']!='zebra']
    groups=[episodes[i]['group'] for i in main]
    text=[{q:answers['text',str(i),'literal','grounded',q] for q in SUBJECTS} for i in range(4)]
    result['literal']={q:{metric:[r[q][metric] for r in text] for metric in ['answer','free_answer','available']}
                       for q in SUBJECTS}
    hard=[]
    for r in rows['rigid','natural']:
        hard.append({**text[r['nearest']],'truth':r['truth'],'group':r['group'],'nearest':r['nearest']})
    result['hard']=paired.summarize([hard[i] for i in main])
    for domain in ['random']+ARMS:
        arms=result[domain]={}
        for c in CONDITIONS:
            vals=rows[domain,c]
            arms[c]=paired.summarize([vals[i] for i in main])
            if c=='natural':
                arms['tasks']={g:paired.summarize([v for v,e in zip(vals,episodes) if e['domain']==g])
                               for g in sorted({e['domain'] for e in episodes})}
            print(domain,c,{q:round(arms[c][q]['score'],4) for q in SUBJECTS+['all']},
                  'unrestricted',{q:round(arms[c][q]['free_accuracy'],4) for q in SUBJECTS})
        a,b,w=[rows[domain,c] for c in CONDITIONS]
        for z,j,k in zip(a,b,w):
            assert (z['country']['slots']==j['country']['slots'])==(domain!='grounded')
            assert z['country']['slots']!=k['country']['slots']
        arms['assignment']=paired.change_check([a[i] for i in main],[b[i] for i in main])
        arms['difference']={}
        for q,field in itertools.product(SUBJECTS+['all'],['answer','free_answer']):
            v={'source':a,'broken':w,'random':rows['random','natural'],'hard':hard}
            measured={k:group_values(t,main,q,field) for k,t in v.items()}
            measured['nearest']=[a[i]['truth']==a[i]['nearest'] for i in main]
            arms['difference'][q+'_'+field]=compare(measured,'source',groups)
    audit=[]
    for i,r in enumerate(episodes):
        entry=dict(domain=r['domain'],id=r['id'],group=r['group'],correct=int(r['truth']),nearest=int(r['nearest']))
        for (domain,c),vals in rows.items():
            one=vals[i]
            for q in SUBJECTS:
                tag='_'.join([domain,c,q])
                record=one[q]
                b=record['board']
                entry[tag]=b.index(record['answer'])
                entry[tag+'_free']=b.index(record['free_answer']) if record['free_answer']>=0 else -1
                assert (entry[tag]==int(r['truth']))==(record['answer']==one['truth'])
        audit.append(entry)
    return result,audit


def main():
    for path in [E/'output.sha256',ask.E/'output.sha256',ask.Z/'beans-scores.sha256']:check(path)
    answers=stored()
    assert len(answers)==N
    base=ask.stored()
    assert len(base)==ask.N
    with (ask.Z/'beans-scored.csv').open() as f:episodes=list(csv.DictReader(f))
    assert len(episodes)==640
    for (g,k,c,arm,q),v in answers.items():
        raw=one_word(q) if arm=='grounded' else ask.prompt('user',q,tuple(v['board']))[0]
        assert H(raw)==v['sha']
        if g!='text' and arm!='grounded':
            assert v['sha']==base[g,k,c,'user',q]['sha']
    result,audit=report(episodes,answers,base)
    save(E/'scores.json',result)
    csvout(E/'scored.csv',audit)
    freeze(E/'scores.sha256',[Path(__file__),E/'scores.json',E/'scored.csv',E/'output.sha256',ROOT/'metrics.py',
             ask.E/'output.sha256',ask.Z/'beans-scores.sha256'])


if __name__=='__main__':main()
