"""Separate geometry, correct word use and successful application on two maps."""
from hear import *
from metrics import csvout,compare,boot_means,interval
import csv


def benchmark(items,target,methods,reference):
    groups=np.array([r['group'] for r in items])
    keep=np.array([not r['duplicate'] for r in items])
    hit={k:np.array([r[k]==r[target] for r in items]) for k in methods}
    n=np.stack([np.bincount([r[k] for r in items],minlength=4) for k in methods])
    return dict(full=compare(hit,reference,groups),
                distinct=compare({k:v[keep] for k,v in hit.items()},reference,groups[keep]),
                hist=dict(zip(methods,n.tolist(),strict=True)))


def literal_correct(data):
    results={}
    for q in JOBS:
        vals=[]
        for i,b in enumerate(BOARDS):
            for j in range(4):
                if q in ['map','remap']:target=(b[j]+int(q=='remap'))%4
                else:target=j
                if q not in ['map','remap'] and i:continue
                if q=='remap' and i:continue
                vals.append(data['fixed',i,'literal'+str(j),q]['answer']==target)
        results[q]=dict(n=len(vals),score=float(np.mean(vals)))
    return results


def main():
    for path in [G/'inputs.sha256',G/'predictions.sha256',J/'scores.sha256',ROOT/'span/speech-scores.sha256']:check(path)
    f=storage();data=verify(f)
    original={r['id']:r for r in csv.DictReader((ROOT/'span/speech-scored.csv').open())}
    speech=jread(J/'key.json')
    with np.load(G/'slots.npz') as p:hard={m:p[m] for m in ['ordinary','polar']}
    table=[]
    for i,k in enumerate(f['keys']):
        k=str(k);b=board(k)
        truth=LEX.index(speech[k]['word']);row=original[k]
        assert speech[k]['group']==row['group'] and int(row['truth'])==truth
        assert b[truth]==int(row['object']) and int(hard['ordinary'][i])==int(row['nearest'])
        result=dict(id=k,group=row['group'],duplicate=int(row['duplicate']),truth=truth,object=b[truth],
                    raw_map=int(row['old_map']),span_map=int(row['map']),raw_remap=int(row['old_remap']),
                    span_remap=int(row['remap']))
        for a,jobs in ROLES.items():
            for q in jobs:
                sample=data['audio',k,a,q]
                v=sample['answer']
                if q=='remap':v=(v-1)%4
                result[a+'_'+q]=v
        result['reassigned_key']=b[(truth+1)%4]
        result['primary_rebound']=b[(b.index(result['primary_map'])+1)%4]
        for a in ['ordinary','polar','centroid']:
            literal='centroid' if a=='centroid' else 'literal'+str(int(hard[a][i]))
            if a!='centroid':
                result[a]=int(hard[a][i])
                result[a+'_rule']=b[result[a]]
            for q in JOBS:
                idx=BOARDS.index(b) if q=='map' else BOARDS.index(relabel(b)) if q=='remap' else 0
                name='map' if q=='remap' else q
                v=data['fixed',idx,literal,name]['answer']
                result[a+'_'+q]=(v-int(q=='remap'))%4
        table.append(result)
    assert len(table)==1639
    maps=[k for k in table[0] if k.endswith('_map') or k.endswith('_rule')]
    remaps=[k for k in table[0] if k.endswith('_remap')]
    words=[k for k in table[0] if k.endswith(('_copy','_cardinal')) or k in hard]
    scores=dict(literal=literal_correct(data),
        original=benchmark(table,'object',maps,'primary_map'),
        remap=benchmark(table,'object',remaps,'primary_remap'),
        word=benchmark(table,'truth',words,'primary_copy'),
        changed_assignment=benchmark(table,'reassigned_key',['reassign_map','primary_map'],'reassign_map'))
    group=[r['group'] for r in table]
    checks={
        'both':[r['primary_map']==r['primary_remap']==r['object'] for r in table],
        'all_four':[r['primary_copy']==r['primary_cardinal']==r['truth'] and r['primary_map']==r['primary_remap']==r['object'] for r in table],
        'word_to_cardinal':[r['primary_copy']==r['primary_cardinal'] for r in table],
        'word_to_object':[board(r['id'])[r['primary_copy']]==r['primary_map'] for r in table],
        'object_follows_board':[r['primary_map']==r['primary_remap'] for r in table],
        'object_follows_word_change':[r['reassign_map']==r['primary_rebound'] for r in table],
        'word_follows_pairing':[r['reassign_copy']==(r['primary_copy']+1)%4 for r in table]}
    scores['checks']={k:dict(n=len(v),count=int(sum(v)),score=float(np.mean(v)),ci95=interval(boot_means(v,group))) for k,v in checks.items()}
    save(G/'scores.json',scores);csvout(G/'scored.csv',table)
    freeze(G/'scores.sha256',[G/'scores.json',G/'scored.csv',G/'predictions.sha256',J/'scores.sha256',ROOT/'span/speech-scores.sha256',ROOT/'metrics.py'])
    print('literal',scores['literal'])
    for k in ['original','remap','word','changed_assignment']:
        print(k,{m:round(v['score'],4) for m,v in scores[k]['full'].items()})
    print('consistency',{k:round(v['score'],4) for k,v in scores['checks'].items()})


if __name__=='__main__':main()

