"""Verified aligned audio excerpts for private listening after inference. No annotations loaded."""
import sys
import subprocess
import soundfile as sf
import numpy as np
from scipy.signal import resample_poly

from common import ROOT,H,jread,check,save,freeze,hashfile
sys.path[:0]=[str(ROOT/p) for p in ('new_songs','song_view')]
from select_audio import dataset,spec,F as NEW
from media import WAV,F as OLD,MEDIA as EXCERPTS

F=ROOT/'song_recall'
MEDIA=ROOT/'cache/song_recall'


def time_agreement(wave,rate,spectrum):
    energy=10*np.log10(1.e-12+np.sum(10**(spectrum/10),axis=0))
    y=resample_poly(wave,20000,rate)
    analysis=np.lib.stride_tricks.sliding_window_view(np.pad(y,(200,200)),400)[::100][:1000]
    power=10*np.log10(np.mean(np.square(analysis)*np.hanning(400),axis=1)+1.e-12)
    corr=np.corrcoef(energy,power)[0,1]
    offsets=range(-12,13)
    align=[np.corrcoef(energy[15:-15],np.roll(power,d)[15:-15])[0,1] for d in offsets]
    return dict(corr=float(corr),peak_shift=offsets[int(np.argmax(align))])


def capture(c,item):
    source=WAV/item['dataset']/(item['name']+'.wav')
    sr=sf.info(source).samplerate
    x,_=sf.read(source,frames=5*sr)
    assert x.ndim==1 and np.isfinite(x).all() and abs(x).max()>0.
    pad=5*sr-len(x)
    assert pad>=0 and pad<sr/100
    digest=H(x.astype('<f8').tobytes())
    x=np.pad(x,(0,pad))
    s=spec(item)
    assert H(s.tobytes())==item['signal'] and s.shape==(128,1000)
    s=s.astype(float)
    match=time_agreement(x,sr,s)
    gain=.8/np.max(np.abs(x))
    audio=MEDIA/(c+'.ogg')
    if not audio.exists():
        command=['ffmpeg','-loglevel','error','-nostdin','-f','f32le','-ar',str(sr),'-ac','1','-i','pipe:0',
                '-map_metadata','-1','-c:a','libopus','-b:a','96k','-vbr','on','-ar','48000','-threads','1',
                '-f','ogg','pipe:1']
        rec=subprocess.run(command,input=(gain*x).astype('<f4').tobytes(),stdout=subprocess.PIPE,check=True)
        audio.write_bytes(rec.stdout)
    replay,rate=sf.read(audio)
    assert rate==48000 and len(replay)==240000
    second=time_agreement(replay,rate,s)
    z=s.reshape(64,2,1000).max(axis=1)[::-1]
    lo,hi=np.percentile(z,[8,99.8])
    k=np.rint(15*np.clip((z-lo)/(hi-lo),0,1)).astype('u1').ravel()
    packed=((k[::2]<<4)|k[1::2]).tobytes()
    (MEDIA/(c+'.bin')).write_bytes(packed)
    return dict(rate=sr,gain=gain,pad=pad,digest=digest,track=hashfile(audio),display=H(packed),
                original=match,replayed=second)


def run():
    check(NEW/'features.sha256')
    check(OLD/'audio.sha256')
    MEDIA.mkdir(exist_ok=True)
    p=F/'listening.json'
    data=jread(p) if p.exists() else {}
    for c,it in dataset().items():
        r=capture(c,it)
        if c in data:
            assert data[c]==r
        data[c]=r
        print(c,round(r['original']['corr'],3),round(r['replayed']['corr'],3),
              r['replayed']['peak_shift'],r['pad'])
        save(p,data)
    assert len(data)==90
    print('Min correlation',min(r['replayed']['corr'] for r in data.values()),
          'max absolute shift',max(abs(r['replayed']['peak_shift']) for r in data.values()),
          'padding max',max(r['pad']/r['rate'] for r in data.values()))
    freeze(F/'listening.sha256',[F/'library.py',NEW/'features.sha256',OLD/'audio.sha256',p])


if __name__=='__main__':
    run()
