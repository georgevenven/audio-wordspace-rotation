"""Original five-second excerpts for the private offline explorer. Never imported during inference."""
import base64
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from common import ROOT,check,jread,save,H,freeze

sys.path.insert(0,str(ROOT/'syllables'))
from extract import SOURCE,COMPLETE,F as PILOT

F=ROOT/'song_view'
MEDIA=ROOT/'cache/song_view'
WAV=Path('/media/george-vengrovski/disk2/raw_data/wav_files_canary_zf_bf_songmae')


def excerpt(c,data):
    file=WAV/data['dataset']/(data['recording']+'.wav')
    info=sf.info(file)
    sr=info.samplerate
    assert info.channels==1 and 5*sr-info.frames<sr/200
    wave,_=sf.read(file,frames=sr*5)
    padded=5*sr-len(wave)
    raw_hash=H(wave.astype('<f8').tobytes())
    wave=np.pad(wave,(0,padded))
    assert wave.shape==(5*sr,) and np.isfinite(wave).all()
    source=np.load(SOURCE/'cache'/(c+'.npy')).astype(float)
    assert source.shape==(128,1000)
    envelope=10*np.log10(np.sum(10**(source/10),axis=0)+1e-12)
    def overlap(x,rate):
        signal=resample_poly(x,20000,rate)
        windows=np.lib.stride_tricks.sliding_window_view(np.pad(signal,(200,200)),400)[::100][:1000]
        power=10*np.log10(np.mean(windows**2*np.hanning(400),axis=1)+1e-12)
        return float(np.corrcoef(power,envelope)[0,1])
    original=overlap(wave,sr)
    peak=np.abs(wave).max()
    assert original>.9 and peak>0
    # One display-only gain for the entire excerpt. No dynamics processing.
    copies=MEDIA/(c+'.ogg')
    gain=.80/peak
    with tempfile.TemporaryDirectory() as d:
        f=Path(d)/'audio.wav'
        sf.write(f,wave*gain,sr,subtype='PCM_24')
        command=['ffmpeg','-loglevel','error','-nostdin','-y','-i',str(f),'-map_metadata','-1',
                 '-c:a','libopus','-b:a','96k','-vbr','on','-ar','48000',str(copies)]
        if not copies.exists():
            subprocess.run(command,check=True)
        out,rate=sf.read(copies)
    assert len(out)==rate*5
    replay=overlap(out,rate)
    assert replay>.89
    # Keep all 1,000 times. Pairwise maxima and 16 display levels on frequency only.
    spec=source.reshape(64,2,1000).max(axis=1)[::-1]
    bottom,top=np.percentile(spec,[8,99.8])
    level=np.rint(15*np.clip((spec-bottom)/(top-bottom),0,1)).astype('uint8').ravel()
    spectrum=(level[::2]<<4)|level[1::2]
    (MEDIA/(c+'.bin')).write_bytes(spectrum.tobytes())
    return dict(sampling_rate=sr,source=raw_hash,padded_samples=padded,gain=float(gain),
                seconds=5,correlation=original,replayed=replay,track=H(copies.read_bytes()),
                display=H(spectrum.tobytes()))


def main():
    check(PILOT/'source.sha256')
    MEDIA.mkdir(exist_ok=True)
    source=jread(PILOT/'source.json')['clips']
    rows={}
    for key in COMPLETE:
        r=excerpt(key,source[key])
        rows[key]=r
        print(key,'envelope',round(r['correlation'],4),'replay',round(r['replayed'],4))
    p=F/'audio.json'
    if p.exists():
        assert jread(p)==rows
    else:
        save(p,rows)
    freeze(F/'audio.sha256',[p,F/'media.py',PILOT/'source.sha256'])


if __name__=='__main__':
    main()
