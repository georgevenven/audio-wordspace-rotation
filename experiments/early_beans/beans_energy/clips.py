"""Make listening copies of the exact source windows, kept out of the portable score archive."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import re
import sys

import numpy as np
import soundfile as sf

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from panel import metarows, ALIGN
from audio_features import load_wave
FLAC=ROOT/'cache/flac'


def one(item):
    idx,rec,features,source=item
    p=ALIGN/'cache'/Path(rec['path']).name
    y,meta=load_wave(p)
    assert all(meta[k]==features[k] for k in ('samples','digest','offset'))
    target=FLAC/f'{idx:03d}.flac'
    # The original lossless excerpts were passed only to local feature extractors.
    sf.write(target,y,16000,format='FLAC',subtype='PCM_16')
    copy,sr=sf.read(target)
    assert len(copy)==len(y) and sr==16000
    corr=float(np.corrcoef(y,copy)[0,1])
    assert corr>.999 and np.max(abs(copy-y))<=1/32768
    f=source['source_file_paths'][0]
    link=source['source_urls'][0]
    if not link:
        key=re.fullmatch(r'inat_([0-9]+)',Path(f).stem)
        link='https://www.inaturalist.org/observations/'+key[1]
    assert link.startswith(('https://xeno-canto.org/','https://www.inaturalist.org/observations/'))
    return dict(index=idx,source=source['source_datasets'][0],original=f,license=source['license'],url=link,
                digest=meta['digest'],seconds=len(y)/16000,offset=meta['offset']/16000,flac_sha256=sha256(target.read_bytes()).hexdigest(),
                correlation=corr)


def main():
    FLAC.mkdir(exist_ok=True,parents=True)
    m={q['id']:q for q in metarows(['t1-description-mcq'])}
    plan=json.loads((ROOT/'panels.json').read_text())['groups']
    rel=json.loads((ROOT/'relations.json').read_text())
    todo=[(4*i+j,file,rel[i]['clips'][j],m[file['id']]) for i,g in enumerate(plan) for j,file in enumerate(g['files'])]
    with ThreadPoolExecutor(max_workers=5) as pool:
        index=list(pool.map(one,todo))
    print(len(index),'FLACs with correct decoded sample counts, lowest correlation',min(r['correlation'] for r in index))
    (ROOT/'sources.json').write_text(json.dumps(index,indent=1)+'\n')


if __name__=='__main__':
    main()
