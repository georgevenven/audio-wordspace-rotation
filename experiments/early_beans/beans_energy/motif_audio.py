"""Frozen encoder on controlled sequences made from the same 288 source windows."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import io
import sys
import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from audio_features import ALIGN, ALPHABET, embed, unit, norm, read, save, load_wave, song

SR=16000
VERSIONS=['replay','background','same_source']
EDGES=list(combinations(range(4),2))
ORDERS=['AABB','ABAB','ABBA']


def rank(name,item):
    return sha256(f'motif1/{name}/{item}'.encode()).hexdigest()


def build_plan(groups):
    plan=[]
    for src in ['inaturalist','xeno-canto']:
        indices=[i for i,g in enumerate(groups) if g['source']==src]
        assert len(indices)==36
        targets=sorted(indices,key=lambda i:rank('order',groups[i]['case']))
        sequence=sorted(indices,key=lambda i:rank('group',groups[i]['case']))
        for n in range(0,len(sequence),4):
            plan.append([dict(case_index=i,order=ORDERS[targets.index(i)%3],source=src,
                              alphabet=len(plan)) for i in sequence[n:n+4]])
    return plan


def rms(y):
    return float(np.mean(y.astype(float)**2)**.5)


def crop(y,n):
    assert len(y)>=n
    pos=(len(y)-n)//2
    return y[pos:pos+n].astype(float),pos


def make_audio(meta,group,rel):
    files=group['files']
    lengths=[v['samples'] for v in rel['clips']]
    order=sorted(range(4),key=lambda i:rank('source',files[i]['id']))
    bg=max(order,key=lambda j:lengths[j])
    ab=[j for j in order if j!=bg and lengths[j]>=2*SR][:2]
    assert len(ab)==2
    tracks={}
    sources={}
    fade=np.sin(np.linspace(0,np.pi/2,128))**2
    def take(j,n):
        y,info=load_wave(ALIGN/'cache'/Path(files[j]['path']).name)
        assert info.items()<=rel['clips'][j].items()
        v,start=crop(y,n)
        sources[str(j)]=dict(start=start,samples=n,digest=info['digest'])
        return v
    for c,j in zip('AB',ab):
        parts=take(j,2*SR).reshape(2,SR)
        parts[:,:128]*=fade
        parts[:,-128:]*=fade[::-1]
        for v in parts:
            assert rms(v)>1.e-8
            v/=rms(v)
        tracks[c]=parts
    background=take(bg,4*SR)
    background/=rms(background)
    seq=meta['order']
    replay=np.concatenate([tracks[c][0] for c in seq])
    source=np.concatenate([tracks[c][seq[:i].count(c)] for i,c in enumerate(seq)])
    assert abs(rms(replay)-1)<1.e-6 and abs(rms(source)-1)<1.e-6
    clips=np.stack([norm(w) for w in (replay,replay+background,source)])
    for i,j in EDGES:
        assert np.array_equal(clips[0].reshape(4,SR)[i],clips[0].reshape(4,SR)[j])==(seq[i]==seq[j])
    assert len({piece.tobytes() for piece in clips[2].reshape(4,SR)})==4
    meta.update(foreground=ab,background=bg,sources=sources,
                audio_hash={name:sha256(x.tobytes()).hexdigest() for name,x in zip(VERSIONS,clips)})
    return clips


def display(z,alphabet):
    x=unit(z-z.mean(axis=1,keepdims=True))
    assert np.allclose(np.linalg.norm(x,axis=-1),1)
    tree=linkage(x.reshape(128,-1),method='average',metric='cosine')
    labels=cut_tree(tree,n_clusters=12).reshape(4,32)
    alpha=sorted(ALPHABET,key=lambda c:rank('symbols',str(alphabet)+c))
    items=[]
    for i in range(4):
        bins=x[i].reshape(4,8,-1)
        blocks=unit(bins.mean(axis=1))
        aligned=[np.mean((bins[a]*bins[b]).sum(1)) for a,b in EDGES]
        pooled=[blocks[a]@blocks[b] for a,b in EDGES]
        items.append(dict(letters=''.join(alpha[k] for k in labels[i]),
                          aligned=[round(100*v) for v in aligned],pooled=[round(100*v) for v in pooled]))
    return items


def get_cell(tracks):
    buf=io.BytesIO()
    np.savez(buf,audio=tracks,digest=sha256(tracks.tobytes()).hexdigest())
    buf.seek(0)
    _,_,spec,w=song.cpu_batch(buf)
    assert spec.shape==(3,128,800)
    return [({},a,b) for a,b in zip(spec,w)]


def main():
    net=song.setup()
    groups=read(ROOT/'panels.json')['groups']
    rel=read(ROOT/'relations.json')
    plan=build_plan(groups)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for num,chunk in enumerate(plan):
            def prepare(m):
                i=m['case_index']
                return make_audio(m,groups[i],rel[i])
            tracks=list(pool.map(prepare,chunk))
            cells=[cell for arr in pool.map(get_cell,tracks) for cell in arr]
            outputs=embed(net,cells)
            if num==0:
                for cell,v in zip(cells[:3],outputs[:3]):
                    alone=embed(net,[cell])[0]
                    for k in ['song','mel']:
                        a=alone[k][1]
                        assert np.linalg.norm(a-v[k][1])/np.linalg.norm(a)<.001
            for j,kind in enumerate(VERSIONS):
                for key in ['song','mel']:
                    x=np.stack([outputs[3*k+j][key][1] for k in range(4)])
                    for m,v in zip(chunk,display(x,num)):
                        m.setdefault('views',{}).setdefault(kind,{})[key]=v
            if (num+1)%6==0:
                print('Alphabet groups ready:',num+1,flush=True)
    rows=sorted([m for chunk in plan for m in chunk],key=lambda q:q['case_index'])
    assert len(set(h for row in rows for h in row['audio_hash'].values()))==216
    save(ROOT/'motif_displays.json',rows)
    print('Checked audio digests, source windows, 216 distinct montages, and individual vs batched inference.')


if __name__=='__main__':
    main()
