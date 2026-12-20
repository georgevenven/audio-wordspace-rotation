"""Check all committed predictions before opening any crow-description reference."""
from choices import answers
from metrics import *
from questions import ORDER
def build():
    rows=jread(D/'crow-description.json')
    assert len(rows)==200 and len({x['paths'][0] for x in rows})==200
    check(C/'rules.sha256')
    afiles={m:answers(C/'runs'/m) for m in ORDER}
    methods=list(afiles)+['rule_time','rule']
    rules=jread(C/'rule_scores.json')
    pred={m:[(afiles[m][r['id']] if m in afiles else rules[r['id']][m])['top'] for r in rows] for m in methods}
    assert all(len(a)==len(rows) and set(a)<=set('ABCD') for a in pred.values())
    freeze(C/'locked.sha256',[C/'runs'/m/'answers.sha256' for m in ORDER]+[C/'rules.sha256',Path(__file__),ROOT/'metrics.py',ROOT/'bridge/fresh.py'])
    return rows,pred,afiles
def score():
    rows,pred,afiles=build();gold=letters(rows,reference(rows))
    correct={k:np.array(v)==np.array(gold) for k,v in pred.items()}
    stats=compare(correct,'neural')
    for k,v in pred.items():
        assert abs(accuracy_official(rows,v,gold)-stats[k]['score'])<1e-10
        stats[k]['answer_distribution']=dict(Counter(v))
        if k in afiles:
            rec=list(afiles[k].values())
            stats[k]['mean_legal_probability']=float(np.mean([np.exp(r['logmass']) for r in rec]))
            stats[k]['input_tokens']=sum(r['tokens'] for r in rec)
        s=stats[k]
        print(f"{k:11s} {s['right']:3d}/200 {s['score']:.3f} CI",np.round(s['ci95'],3),'paired difference',round(s['diff'],3),np.round(s['diff_ci95'],3),s['wins'],s['losses'])
    table=[]
    for i,r in enumerate(rows):
        table.append(dict(id=r['id'],audio=Path(r['paths'][0]).stem,gold=gold[i],**{k:v[i] for k,v in pred.items()}))
    save(C/'scores.json',stats)
    csvout(C/'scored.csv',table)
    extra={}
    for key in ['mel','neural','render','duration','text','decoder']:
        extra[key]=compare(correct,key)
    save(C/'paired.json',extra)
    print('gold answer counts',dict(Counter(gold)))
if __name__=='__main__':score()
