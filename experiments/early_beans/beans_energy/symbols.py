"""Remove a recording's static component before discretizing its timeline."""
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
import numpy as np
from hashlib import sha256
from pathlib import Path
import sys
from scipy.cluster.hierarchy import cut_tree, linkage

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from audio_features import ALIGN,ALPHABET,unit,batch,embed,save,read,song


def statistics(groups):
    result = {}
    for enc in ['song','mel']:
        strings=[g[enc]['codes'] for g in groups]
        all_words=[w for s in strings for w in s]
        result[enc]=dict(mean_distinct=float(np.mean([len(set(w)) for w in all_words])),
                         constant=sum(len(set(w))==1 for w in all_words),
                         pairs_with_overlap=sum(bool(set(a)&set(b)) for g in strings for a,b in combinations(g,2)),
                         total_pairs=len(strings)*6)
    return result


def main():
    groups=read(ROOT/'panels.json')['groups']
    raw=read(ROOT/'relations.json')
    net=song.setup()
    out=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,g in enumerate(groups):
            cells=list(pool.map(batch,[ALIGN/'cache'/Path(q['path']).name for q in g['files']]))
            assert raw[i]['clips']==[r[0] for r in cells] and raw[i]['case']==g['case']
            outputs=embed(net,cells)
            item=dict(case=g['case'])
            for enc in ['song','mel']:
                z=np.stack([r[enc][1] for r in outputs])
                # Subtract each clip's time average. Keep directions of deviations in shared coordinates.
                centered=unit(z-z.mean(axis=1,keepdims=True))
                labels=cut_tree(linkage(centered.reshape(128,-1),method='average',metric='cosine'),n_clusters=12).ravel()
                alpha=sorted(ALPHABET,key=lambda c:sha256((g['case']+c).encode()).digest())
                codes=[''.join(alpha[int(v)] for v in code) for code in labels.reshape(4,32)]
                item[enc]=dict(codes=codes)
            out.append(item)
    report=dict(before=statistics(raw),after=statistics(out))
    print(json.dumps(report,indent=1))
    save(ROOT/'symbols.json',out)
    save(ROOT/'diagnostic.json',report)


if __name__ == '__main__':
    main()
