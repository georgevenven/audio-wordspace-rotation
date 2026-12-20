"""Inspect the first unlabelled flight questions at a common scale."""
from catalog import *
import soundfile as sf
from PIL import Image,ImageDraw
from scipy.signal import stft
from scipy.ndimage import gaussian_filter
from matplotlib import colormaps

def patch(r):
    p=locate(r['paths'][0])
    y,sr=sf.read(p,frames=480000,dtype='float32')
    assert sr==16000 and y.ndim==1
    f,t,z=stft(y,sr,nperseg=384,noverlap=320,nfft=512)
    z=np.abs(z)**2
    background=np.maximum(1e-13,np.median(z,axis=1,keepdims=True))
    db=10*np.log10(1+z/background)
    v=gaussian_filter(db,(.75,1.2))
    rgb=colormaps['inferno'](np.clip((v[::-1]-4)/16,0,1),bytes=True)[:,:,:3]
    return Image.fromarray(rgb).resize((480,112),Image.Resampling.LANCZOS)

def make():
    qs=[r for r in rows(REF) if not names_in(r)][:12]
    whole=Image.new('RGB',(964,6*116),'white')
    for i,r in enumerate(qs):
        whole.paste(patch(r),(484*(i%2),116*(i//2)))
    whole.save(ROOT/'cache/night.png')
if __name__=='__main__':make()
