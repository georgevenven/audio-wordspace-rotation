"""Test every full reply on both original and transformed questions."""
from collections import defaultdict
import csv

from open_questions import (F,G,S,ROOT,H,check,freeze,jread,save,board,relabel,BOARDS,
                            LEX,THINGS,PAIR,CHOICES,QUESTIONS,STYLES,records,np)
from align import ANSWERS
from metrics import csvout,compare

DIRECTIONS=('north','east','south','west')
HOURS=('12','3','6','9')
NEW=CHOICES+('literal','plain','role')


def labels(task,b):
    return dict(copy=LEX,cardinal=DIRECTIONS,clock=HOURS,opposite=LEX[2:]+LEX[:2],
                map=[THINGS[i] for i in b],remap=[THINGS[i] for i in relabel(b)])[task]


def which(output,options,strict=False):
    if not output['ended']:
        return -1
    text=output['answer'].strip()
    if not strict:
        text=text.casefold()
    return options.index(text) if text in options else -1


def comparison(items,names,main):
    return compare({name:np.array([r[name] for r in items],int) for name in names},
                   main,[r['group'] for r in items])


def one(answers):
    keys=list(csv.DictReader((G/'scored.csv').open()))
    table=[]
    text={}
    for q in QUESTIONS:
        for i,b in enumerate(BOARDS):
            if i and q not in ('map','remap'):
                continue
            m=BOARDS.index(relabel(b)) if q=='remap' else i
            kind='map' if q=='remap' else q
            text[q,i]=[which(answers['reference',kind,m,j],labels(q,b)) for j in range(5)]
    for info in keys:
        uid=info['id']
        y=int(info['truth'])
        b=board(uid)
        assert b[y]==int(info['object'])
        row=dict(key=uid,group=info['group'],truth=LEX[y],duplicate=bool(int(info['duplicate'])))
        for q in QUESTIONS:
            options=labels(q,b)
            i=BOARDS.index(b) if q in ('map','remap') else 0
            row[q+'_target']=options[y]
            for arm in STYLES:
                out=answers['recording',q,uid,arm]
                a=which(out,options)
                row[q+'_'+arm]=a
                row[q+'_'+arm+'_ok']=int(a==y)
                if arm=='primary':
                    row[q+'_case']=int(which(out,options,True)==y)
                    row[q+'_valid']=int(a>=0)
                    row[q+'_ended']=int(out['ended'])
                if arm=='reassign':
                    row[q+'_new']=int(a==(y+1)%4)
            for name,j in [('mean',4),('literal',y),('nearest',int(info['ordinary'])),('polar',int(info['polar']))]:
                a=text[q,i][j]
                row[q+'_'+name]=a
                row[q+'_'+name+'_ok']=int(a==y)
            if q in QUESTIONS[:4]:
                row[q+'_restricted_ok']=int(int(info['primary_'+q])==y)
        for key in (*STYLES,'literal','nearest','mean','polar','restricted'):
            fields=[row[q+'_'+key+'_ok'] for q in QUESTIONS[:4]]
            row['all4_'+key]=int(all(fields))
            if key!='restricted':
                a=[row[q+'_'+key] for q in QUESTIONS]
                row['all6_'+key]=int(all(p==y for p in a))
                row['coherent_'+key]=int(a[0]>=0 and len(set(a))==1)
        row['all4_case']=int(all(row[q+'_case'] for q in QUESTIONS[:4]))
        row['all6_case']=int(all(row[q+'_case'] for q in QUESTIONS))
        row['newkey_all6']=int(all(row[q+'_new'] for q in QUESTIONS))
        row['map_equivariance']=int(row['map_primary']>=0 and row['map_primary']==row['remap_primary'])
        table.append(row)
    assert len(table)==1639 and sum(r['all4_restricted'] for r in table)==1498
    def report(part):
        summary={}
        for q in QUESTIONS:
            fields=[f'{q}_{s}_ok' for s in (*STYLES,'literal','nearest','mean','polar')]
            if q in QUESTIONS[:4]:
                fields.append(q+'_restricted_ok')
            fields.extend(q+'_'+suffix for suffix in ('case','valid','ended','new'))
            summary[q]=comparison(part,fields,q+'_primary_ok')
        for key in ('all4','all6','coherent'):
            fields=[v for v in part[0] if v.startswith(key+'_')]
            if key=='all6':
                fields.extend(['newkey_all6','map_equivariance'])
            summary[key]=comparison(part,fields,key+'_primary')
        return summary
    result={k:report(items) for k,items in [('all',table),('distinct',[t for t in table if not t['duplicate']])]}
    result['text']={q:dict(n=len(v)*4,correct=sum(a==i for row in v for i,a in enumerate(row[:4])))
                    for q in QUESTIONS if (v:=[row for (w,j),row in text.items() if w==q])}
    return table,result


def two(answers):
    pairing=jread(S/'pairings.json')
    raw=jread(S/'pair-truth.json')
    audio=jread(S/'geometry.json')
    hard=list(csv.DictReader((S/'pairs.csv').open()))
    restricted={r['key']:r for r in hard}
    table=[]
    for uid,d in raw.items():
        i,j=d['request'],d['reply']
        left,right=pairing[uid]
        l=np.array(audio[left]['plain'])
        r=np.array(audio[right]['plain'])
        t=dict(key=uid,**d)
        for m,rule in enumerate(PAIR):
            y=i^j^m
            t[rule+'_target']=y
            a=answers['pair',rule,uid,'mapped']
            t[rule+'_ended']=int(a['ended'])
            t[rule+'_case']=int(which(a,ANSWERS,True)==y)
            for k in CHOICES:
                t[rule+'_'+k]=which(answers['pair',rule,uid,k],ANSWERS)
            t[rule+'_literal']=which(answers['literal_pair',rule,i+2,j],ANSWERS)
            t[rule+'_plain']=which(answers['literal_pair',rule,int(l.argmax()),int(r.argmax())],ANSWERS)
            t[rule+'_role']=int(l[2:].argmax())^int(r[:2].argmax())^m
            t[rule+'_restricted']=int(restricted[uid][rule+'_mapped'])
            for name in (*NEW,'restricted'):
                t[rule+'_'+name+'_ok']=int(t[rule+'_'+name]==y)
            t[rule+'_valid']=int(t[rule+'_mapped']>=0)
        for name in (*NEW,'restricted'):
            t['both_'+name]=int(t['normal_'+name+'_ok'] and t['inverse_'+name+'_ok'])
            a=t['normal_'+name]
            t['opposite_'+name]=int(a>=0 and a^1==t['inverse_'+name])
        table.append(t)
    assert len(table)==1512
    def summarize(part):
        items=defaultdict(dict)
        for t in part:
            items[t['group'],t['block'],t['request']][t['reply']]=t
        pairs=[]
        for (group,_,_),entries in items.items():
            assert set(entries)=={0,1}
            pairs.append(dict(group=group,**{name:int(all(r['both_'+name] for r in entries.values()))
                                  for name in (*NEW,'restricted')}))
        result=dict(four=comparison(pairs,[*NEW,'restricted'],'mapped'),groups=len(set(t['group'] for t in part)))
        for name in ('both','opposite'):
            result[name]=comparison(part,[k for k in part[0] if k.startswith(name+'_')],name+'_mapped')
        for q in PAIR:
            keys=[q+'_'+n+'_ok' for n in (*NEW,'restricted')]+[q+'_valid',q+'_case',q+'_ended']
            result[q]=comparison(part,keys,q+'_mapped_ok')
        return result
    first=[r for r in table if r['block']==0]
    assert len(first)==496
    return table,dict(first=summarize(first),all=summarize(table))


def validate():
    check(F/'answers.sha256')
    check(S/'scores.sha256')
    outputs=records()
    assert len(outputs)==35762
    first,a=one(outputs)
    second,b=two(outputs)
    for q in (*QUESTIONS,'all4','all6','coherent'):
        print(q,{k:round(t['score'],4) for k,t in a['all'][q].items()})
    for q,t in b['first'].items():
        if q!='groups':
            print(q,{k:round(m['score'],4) for k,m in t.items()})
    print('Literal',a['text'])
    print('Cut',sum(not item['ended'] for item in outputs.values()))
    save(F/'scores.json',dict(single=a,paired=b))
    csvout(F/'directions.csv',first)
    csvout(F/'dialogues.csv',second)
    freeze(F/'scores.sha256',[F/'answers.sha256',S/'scores.sha256',F/'directions.csv',F/'dialogues.csv',
           F/'scores.json',ROOT/'metrics.py'])


if __name__=='__main__':
    validate()
