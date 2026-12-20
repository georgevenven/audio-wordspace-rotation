"""Export only the first controlled example for each source for local listening."""
import sys
from pathlib import Path
from hashlib import sha256
import numpy as np
import soundfile as sf

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from motif_audio import read, save, build_plan
from local_repeat_audio import waveforms,VERSIONS


def main():
    groups=read(ROOT/'panels.json')['groups']
    rel=read(ROOT/'relations.json')
    control=read(ROOT/'local_repeat_displays.json')
    plan=sorted([r for t in build_plan(groups) for r in t],key=lambda r:r['case_index'])
    files=[]
    for i in [0,1]:
        m=plan[i]
        signals=waveforms(m,groups[i],rel[i])
        assert m['audio_hash']==control[i]['audio_hash']
        for k,y in zip(VERSIONS,signals):
            name=f'blocks_{i}_{k}.flac'
            target=ROOT/'cache/flac'/name
            sf.write(target,y,16000,format='FLAC',subtype='PCM_16')
            check,sr=sf.read(target)
            assert np.max(np.abs(y-check))<=1/32768 and sr==16000 and len(check)==64000
            files.append(dict(name=name,i=i,condition=k,digest=sha256(target.read_bytes()).hexdigest()))
    save(ROOT/'motif_listening.json',files)
    print('All six 4-second listening examples passed waveform checks.')


if __name__=='__main__':
    main()
