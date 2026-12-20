"""Verify separate archive replays and a full five-file local SongMAE inference."""
from pathlib import Path
import csv

import numpy as np
from common import ROOT, jread, freeze, save, hashfile


def normalize(x):
    return x/np.linalg.norm(x,axis=1,keepdims=True)


def main():
    f=ROOT/'cache'
    root=ROOT/(f/'ask-location').read_text().strip()
    for line in (root/'SHA256SUMS.txt').read_text().splitlines():
        h,path=line.split('  ',1)
        assert hashfile(root/path)==h
    with (root/'proof/questions.csv').open() as fp:
        row=next(csv.DictReader(fp))
    ran=(f/'ask-live.log').read_text().splitlines()
    assert len(ran)==4 and all('verified' in r for r in ran)
    with np.load(root/'induction/codes.npz') as z:
        u=dict(zip(z['sources'],z['codes']))
    x=np.stack([u[row[v]][:1536] for v in 'ABCDQ']).astype(float)
    files=list(map(Path,(f/'ask-audio-paths').read_text().splitlines()))
    assert [p.stem for p in files]==[row[v] for v in 'ABCDQ']
    coded=np.load(f/'ask-encoded.npy',allow_pickle=False).astype(float)
    cos=np.sum(normalize(x)*normalize(coded),axis=1)
    assert x.shape==coded.shape==(5,1536) and np.min(cos)>.99999
    output=jread(f/'ask-audio.log')
    assert output['source']=='live' and output['projection_check']=='new input'
    if output['complete_one_letter']:
        assert output['reference_to_letter'][output['reference']]==output['first_token']
        assert output['next_token']=='<|eot|>'
    assert abs(sum(output['probability_by_reference'].values())+output['other_token_probability']-1)<1e-6
    result=dict(archive=hashfile(ROOT/'release/ask-five-sounds.zip'),live_examples=ran,
                same_recordings=row['item'],cosine_cpu_to_original=cos.tolist(),
                input_file_stems=[p.stem for p in files],direct_audio=output)
    path=ROOT/'talk/verified.json'
    save(path,result)
    print('Live examples',len(ran),'waveform check',row['item'],'minimum cosine',min(cos))
    print('Glimmer chose',output['reference'],'direct',output['cosine_reference'],'released',row['truth'])
    freeze(ROOT/'talk/verified.sha256',[path,Path(__file__),ROOT/'talk/check.py',ROOT/'talk/ask.py',
        ROOT/'talk/guide.md',ROOT/'talk/package.py',ROOT/'letters/templates.py',ROOT/'speak/scores.sha256',
        ROOT/'free/scores.sha256',ROOT/'release/ask-five-sounds.zip'])


if __name__=='__main__':
    main()
