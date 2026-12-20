"""Compare recurrence displays with the existing symbols on unmodified clips."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from motif_audio import read,save,display,EDGES,ALIGN,embed,unit,song
from audio_features import batch
from local_repeat_audio import dynamic


def sliding(x):
    blocks=np.stack([x[i:i+8] for i in range(25)])
    b=unit(blocks-blocks.mean(1,keepdims=True)).reshape(25,-1)
    cos=b@b.T/8
    i,j=np.triu_indices(25,k=8)
    assert len(i)==153
    k=cos[i,j].argmax()
    return dict(score=round(100*cos[i[k],j[k]]),starts=[int(i[k]),int(j[k])])


def main():
    net=song.setup()
    groups=read(ROOT/'panels.json')['groups']
    rel=read(ROOT/'relations.json')
    letters=read(ROOT/'symbols.json')
    out=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,g in enumerate(groups):
            cells=list(pool.map(batch,[ALIGN/'cache'/Path(q['path']).name for q in g['files']]))
            assert [r[0] for r in cells]==rel[i]['clips']
            outputs=embed(net,cells)
            items={}
            for key in ['song','mel']:
                x=np.stack([q[key][1] for q in outputs])
                views=display(x,i)
                codes=letters[i][key]['codes']
                old=np.array(list(''.join(codes)))
                new=np.array(list(''.join(q['letters'] for q in views)))
                assert np.array_equal(old[:,None]==old[None,:],new[:,None]==new[None,:])
                for v,z,w in zip(views,x,codes):
                    v.update(dynamic=dynamic(z),sliding=sliding(z),letters=w)
                items[key]=views
            out.append(items)
    save(ROOT/'natural_displays.json',out)
    print('Verified all 288 source excerpts and the partitions of all original SongMAE and log-mel symbols.')


if __name__=='__main__':
    main()
