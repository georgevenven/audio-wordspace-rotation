"""Check data separation, tile identity, every decision, group counts and top-label uncertainty."""
import sys,json,csv
from pathlib import Path
from hashlib import sha256
from collections import Counter
import numpy as np
from scipy.stats import binomtest
from PIL import Image
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from evaluate import csvread,TASKS,read,check_hash
def main():
    for name in ['locked.sha256','responses.sha256','blind.sha256','corrections.sha256','local.sha256']:check_hash(name)
    first=(ROOT/'predict_before_io_fix.py').read_text()
    assert first.replace('ratings=trial,pitch=H','ratings=trial,pitch_seeds=H')==(ROOT/'predict.py').read_text()
    original=(ROOT/'initial.sha256').read_text().replace('  predict.py\n','  predict_before_io_fix.py\n')
    for line in original.splitlines():
        h,p=line.split('  ',1);assert sha256((ROOT/p).read_bytes()).hexdigest()==h
    assignments=read(ROOT/'assignment.json');m=read(ROOT/'measurements.json')
    audit=read(ROOT/'audit.json')
    answers={}
    for tag,r in assignments.items():
        record=audit[tag]
        assert record['model']=='gpt-6.3-astra' and record['reasoningEffort']=='low' and record['runs']==1
        x=np.loadtxt(ROOT/'responses'/f'{tag}.txt',dtype=int)
        assert np.all(x[:,0]==np.arange(len(x))+1) and (x[:,1:].sum(1)==100).all()
        assert x.shape==(record['lines'],5)
        answers[tag]=x[:,1:]/100
        for page,n in enumerate(record['images']):
            with Image.open(ROOT/'inputs'/n) as image:
                for i in range(27):
                    x0=(i%3)*460+40;y0=(i//3)*170
                    px=image.crop((x0,y0,x0+418,y0+165)).tobytes()
                    assert sha256(px).hexdigest()==m[r['clips'][page*27+i]]['sha']
    rows=csvread(ROOT/'scored.csv')
    assert len(rows)==len({r['id'] for r in rows})==4940
    assert len({r['path'] for r in rows})==3733
    assert all(int(q['shown'])==(q['path'] in m) for q in rows)
    unshown=[q for q in rows if q['shown']=='0']
    assert len(unshown)==4724 and len({q['path'] for q in unshown})==3574
    outputs={}
    for k in ['perch','song']:
        tags={x['grouped']:name for name,x in assignments.items() if x['encoding']==k}
        ga=answers[tags[True]]
        items=dict(zip(assignments[tags[False]]['clips'],answers[tags[False]],strict=True))
        ia=np.asarray([items[p] for p in assignments[tags[True]]['clips']]).reshape(27,3,4).mean(1)
        z=np.load(ROOT/f'{k}_graph.npz')
        emb=np.load(ROOT/f'{k}.npz')
        assert (z['paths']==emb['paths'][~emb['silent']]).all()
        ix={p:j for j,p in enumerate(z['paths'])}
        assert len(ix)==3731
        for col,a in [('group',ga),('single',ia)]:
            v=a[z['group']]
            for _ in range(3):
                v=v[z['neighbors']].mean(1)
            for t,task in enumerate(TASKS):
                rec=[r for r in rows if r['task']==task]
                expected=[v[ix[r['path']],t] if r['path'] in ix else 0.0 for r in rec]
                y=np.asarray([float(q[k+'_'+col+'_score']) for q in rec])
                assert np.max(abs(y-expected))<1e-11
                assert all(int(r[k+'_'+col])==(r['path'] in ix and v[ix[r['path']]].argmax()==t) for r in rec)
                ranks=np.asarray([int(q[k+'_'+col+'_rank']) for q in rec])
                assert ranks.sum()==len(rec)//2 and min(y[ranks==1])>=max(y[ranks==0])
        desc=[q for q in csvread(ROOT/'groups.csv') if q['encoder']==k]
        values=Counter((r['typical_correct'],r['individual_correct']) for r in desc)
        win=values['1','0'];loss=values['0','1']
        out=dict(groups=len(desc),wins=win,losses=loss,matched_exact_p=float(binomtest(win,win+loss).pvalue),
                 modes=dict(Counter(q['modal'] for q in desc)),
                 majority=sum(float(q['purity'])>.5 for q in desc),
                 ties=sum(sum(int(q[t])==int(q['modal_n']) for t in ['Aves','Amphibia','Insecta','Mammalia'])>1 for q in desc))
        assert not out['ties']
        outputs[k]=out
    outputs.update(verified_rows=len(rows),unshown=len(unshown),displayed=len(m),valid_answers=sum(map(len,answers.values())),tiles=len(assignments)*81)
    print(json.dumps(outputs,indent=1))
    (ROOT/'checks.json').write_text(json.dumps(outputs,indent=1)+'\n')
if __name__=='__main__':main()
