"""Pixel-matched spectrogram and self-similarity panels from the public waveforms."""
from common import *
import soundfile as sf
import numpy as np
from scipy.signal import stft
from matplotlib import colormaps
from PIL import Image,ImageDraw,ImageFont

V=ROOT/'vision'
MODES=['spec','joint','conventional','wrong','matrix','blank']
FONTS=Path('/usr/share/fonts/truetype/dejavu')
font=ImageFont.truetype(str(FONTS/'DejaVuSans.ttf'),19)
bold=ImageFont.truetype(str(FONTS/'DejaVuSans-Bold.ttf'),20)
INK='#192f45'
x0,x1=79,983
top,bottom,h=45,435,272

def axes():
    page=Image.new('RGB',(1008,756),'white')
    draw=ImageDraw.Draw(page)
    for y0,title,step in [(top,'Frequency  (kHz)',.5),(bottom,'Time  (s)   /   Pairwise similarity',.5)]:
        draw.text((x0,y0-24),title,font=bold,fill=INK,anchor='lm')
        units=5.5 if y0==top else 3
        for k in np.arange(0,units+step,step):
            y=y0+h-int(round(h*k/units))
            draw.line((x0-7,y,x0,y),fill=INK,width=2)
            draw.text((x0-12,y),f'{k:g}',font=font,fill=INK,anchor='rm')
        for i in range(13):
            x=x0+round((x1-x0)*i/12)
            draw.line((x,y0+h,x,y0+h+6),fill=INK,width=2)
            if i%2==0:
                draw.text((x,y0+h+12),f'{i/4:g} s',font=font,fill=INK,anchor='mt')
        draw.rectangle((x0-1,y0-1,x1,y0+h),fill='#f3f5f8',outline=INK)
    return page
AXES=axes()

def panels(row,other):
    p=locate(row['paths'][0])
    y,sr=sf.read(p,dtype='float32')
    assert y.shape==(48000,) and sr==16000 and hashfile(p)==p.stem
    f,t,s=stft(y,fs=sr,nperseg=512,noverlap=432)
    db=20*np.log10(np.maximum(1e-10,abs(s[f<=5500])))
    magnitude=np.clip((db-db.max()+50)/50,0,1)
    rgb=colormaps['inferno'](magnitude,bytes=True)[:,:,:3]
    def tile(a):
        return Image.fromarray(a[::-1]).resize((x1-x0,h),Image.Resampling.BILINEAR)
    spec=tile(rgb)
    def matrix(r,key):
        path=ROOT/'cache/vision'/(Path(r['paths'][0]).stem+'.npz')
        with np.load(path) as d:
            m=d[key]
            assert m.shape==(601,601,3)
            return tile(m)
    joint=matrix(row,'rgb')
    lower={'joint':joint,'matrix':joint,'conventional':matrix(row,'mel'),'wrong':matrix(other,'rgb')}
    pages={}
    for mode in MODES:
        page=AXES.copy()
        if mode not in ['matrix','blank']:page.paste(spec,(x0,top))
        if mode in lower:page.paste(lower[mode],(x0,bottom))
        pages[mode]=np.asarray(page)
    assert all(np.array_equal(pages[m][:bottom],pages['spec'][:bottom]) for m in MODES[:4])
    assert np.array_equal(pages['joint'][bottom:],pages['matrix'][bottom:])
    return pages

def items():
    rows=jread(D/'crow-description.json')
    for i,r in enumerate(rows):
        other=rows[(i+1)%len(rows)]
        yield r,panels(r,other)

if __name__=='__main__':
    row,images=next(items())
    Image.fromarray(images['joint']).save(V/'example.png')
