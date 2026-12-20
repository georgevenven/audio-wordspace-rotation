"""Choose a common symbol inventory by reference coverage, without checking accuracy."""
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import numpy as np
import soundfile as sf
from scipy.cluster.hierarchy import linkage,cut_tree

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from common import BASE,ALPHA,check,read,save,order
from audio_codes import build,cpu,features,convert,unit
SIZES=(4,6,8,12)


def recode(outputs,key,case):
    x=[q[key] for q in outputs]
    blocks=np.concatenate(x)
    z=unit(blocks-blocks.mean(axis=0,keepdims=True))
    tree=linkage(z,method='average',metric='cosine')
    cuts=cut_tree(tree,n_clusters=sorted(SIZES,reverse=True))
    abc=order('symbols/'+case,ALPHA)
    results={}
    for k,ids in zip(sorted(SIZES,reverse=True),cuts.T):
        assert set(ids)==set(range(k))
        results[k]=[''.join(abc[v] for v in code) for code in np.split(ids,np.cumsum([len(a) for a in x])[:-1])]
    return results


def coverage(strings):
    audit={}
    for k in SIZES:
        score=0
        record={}
        for enc in ['song','mel']:
            ref,shared,exclusive,tied,empty=0,0,0,0,0
            for c in strings[k]:
                a,b,x,y,*_=map(set,c[enc])
                ref+=int(bool(a-b) and bool(b-a))
                shared+=sum(bool(t&(a|b)) for t in [x,y])
                exclusive+=sum(bool(t&(a^b)) for t in [x,y])
                empty+=int(not (x|y)&(a|b))
                tied+=int(c[enc][0]==c[enc][1])
            score+=exclusive
            record[enc]=dict(distinctive_refs=ref,events_overlap=shared,events_exclusive=exclusive,
                             cases_without_overlap=empty,identical_refs=tied)
        audit[str(k)]=dict(total=score,**record)
        print(k,score,record,flush=True)
    selected=max(SIZES,key=lambda k:(audit[str(k)]['total'],k))
    return dict(by_size=audit,selected=selected)


def main():
    check('source.sha256')
    check('coverage_plan.sha256')
    sys.path.insert(0,str(BASE/'beans_probes'))
    import song
    net=song.setup()
    rows=read('cases.json')
    old=read('codes12.json')
    clips=read('audio.json')
    original=read('continuous.json')
    strings={k:[] for k in SIZES}
    with ThreadPoolExecutor(max_workers=5) as pool:
        for start in range(0,len(rows),4):
            group=rows[start:start+4]
            signals=list(pool.map(build,group))
            assert [m for _,m in signals]==clips[start:start+4]
            packed=list(pool.map(lambda a:cpu(a[0],song),signals))
            outputs=features(net,[s for trial in packed for s in trial])
            for j,r in enumerate(group):
                bundle=outputs[6*j:6*j+6]
                values={key:recode(bundle,key,r['key']) for key in ['song','mel']}
                for key in ('song','mel'):
                    assert np.allclose(convert(bundle,key,r['key'])[1],original[start+j][key],atol=1e-6)
                for k in SIZES:
                    item=dict(id=r['id'],song=values['song'][k],mel=values['mel'][k])
                    if k==12:
                        assert item==old[start+j]
                    strings[k].append(item)
                np.savez_compressed(ROOT/'cache'/('z'+r['id']+'.npz'),**{name+str(i):v.astype('float32')
                                       for i,t in enumerate(bundle) for name,v in t.items()})
    summary=coverage(strings)
    for k in SIZES:
        if k!=12:
            save('codes'+str(k)+'.json',strings[k])
    save('coverage.json',summary)
    save('codes.json',strings[summary['selected']])
    print('Selected',summary['selected'],'states per scene after verifying all initial strings.')


if __name__=='__main__':
    main()
