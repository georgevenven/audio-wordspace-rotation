"""A second test in which both repeated excerpts share a source recording."""
from pathlib import Path
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from motif_audio import (read,save,make_audio,build_plan,unit,display,norm,song,
                         embed,get_cell,EDGES,SR,ALIGN,load_wave,rms,crop)

VERSIONS=['clean','equal','louder']


def waveforms(m,group,rel):
    prev=make_audio(m,group,rel)
    order=m['order']
    a=prev[0].reshape(4,SR)[0].astype(float)
    b=prev[2].reshape(4,SR)[order.index('A',1)].astype(float)
    parts={'A':a/rms(a),'B':b/rms(b)}
    clean=np.concatenate([parts[c] for c in order])
    other=group['files'][m['background']]
    y,_=load_wave(ALIGN/'cache'/Path(other['path']).name)
    bg,_=crop(y,4*SR)
    bg/=rms(bg)
    assert abs(rms(clean)-1)<1e-6
    clips=np.stack([norm(clean+ratio*bg) for ratio in (0,1,2)])
    for i,j in EDGES:
        assert np.array_equal(clips[0].reshape(4,SR)[i],clips[0].reshape(4,SR)[j])==(order[i]==order[j])
    m['audio_hash']={name:sha256(x.tobytes()).hexdigest() for name,x in zip(VERSIONS,clips)}
    m['foreground']=m['foreground'][:1]
    m['sources']={k:v for k,v in m['sources'].items() if int(k) in (m['foreground'][0],m['background'])}
    return clips


def dynamic(x):
    a=x.reshape(4,8,-1)
    y=unit(a-a.mean(axis=1,keepdims=True))
    return [round(100*np.mean((y[i]*y[j]).sum(1))) for i,j in EDGES]


def main():
    net=song.setup()
    groups=read(ROOT/'panels.json')['groups']
    rel=read(ROOT/'relations.json')
    plan=build_plan(groups)
    prev=read(ROOT/'motif_displays.json')
    with ThreadPoolExecutor(max_workers=4) as pool:
        for num,chunk in enumerate(plan):
            def prepare(m):
                i=m['case_index']
                out=waveforms(m,groups[i],rel[i])
                assert m['foreground']==prev[i]['foreground'][:1] and m['background']==prev[i]['background']
                assert m['order']==prev[i]['order'] and m['alphabet']==prev[i]['alphabet']
                return out
            clips=list(pool.map(prepare,chunk))
            cells=[cell for arr in pool.map(get_cell,clips) for cell in arr]
            outputs=embed(net,cells)
            for j,ver in enumerate(VERSIONS):
                for key in ['song','mel']:
                    x=np.stack([outputs[3*k+j][key][1] for k in range(4)])
                    for m,v,z in zip(chunk,display(x,num),x):
                        v['dynamic']=dynamic(z)
                        m.setdefault('views',{}).setdefault(ver,{})[key]=v
            if (num+1)%6==0:
                print('Local groups ready:',num+1,flush=True)
    rows=sorted([m for chunk in plan for m in chunk],key=lambda q:q['case_index'])
    assert len(set(h for row in rows for h in row['audio_hash'].values()))==216
    save(ROOT/'local_repeat_displays.json',rows)
    print('Checked new windows, repeated blocks, distinct mixtures and all targets.')


if __name__=='__main__':
    main()
