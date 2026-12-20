"""Render identical measurement tiles for the grouped and individual prompts."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np
from scipy import signal,ndimage
from PIL import Image,ImageFont,ImageDraw
from matplotlib import colormaps
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT.parent/'beans_alignment/paired')]
from features import path_map,read
from measurements import load,describe,SR
IN=ROOT/'inputs'
NAMES={'a17':('perch',True,0),'b39':('perch',False,202779),'k26':('song',True,0),'m84':('song',False,12744)}
def font(size,bold=False):
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if bold else '')+'.ttf',size)
dark='#0a101d'
tilew=418
tileh=165
def spec(y):
    # Peak-contrast excerpt of fixed duration, preserving stationary calls.
    hop=80
    f,t,s=signal.stft(y,fs=SR,nperseg=512,noverlap=512-hop)
    p=abs(s)**2
    noise=np.quantile(p,.18,axis=1,keepdims=True)
    v=np.maximum(p-.72*noise,p*.24)/(noise+np.max(noise)*1e-4+np.max(p)*1e-6+1e-20)**.28
    v[f<120]*=.018
    n=500 # 2.5 s
    a=v[f>=150].sum(axis=0)**.36
    start=0 if len(a)<=n else int(np.argmax(np.convolve(a,np.ones(n),mode='valid')))
    seg=v[:,start:start+n]
    dec=10*np.log10(seg/max(np.percentile(seg,99.98),1e-24)+1e-12)
    out=np.clip((dec+39)/40,0,1)
    out=np.pad(out,((0,0),(0,n-seg.shape[1])))
    rgb=(colormaps['inferno'](out[::-1])[:,:,:3]*255).astype(np.uint8)
    return Image.fromarray(rgb).resize((384,130),Image.Resampling.LANCZOS),start*hop/SR
def tile(y,stats):
    pic,start=spec(y)
    img=Image.new('RGB',(tilew,tileh),dark)
    img.paste(pic,(27,5))
    d=ImageDraw.Draw(img,'RGBA')
    for f in [0,2,4,6,8]:
        yi=5+int(129*(1-f/8))
        d.text((19,max(8,min(yi,130))),str(f),font=font(12),fill='#c5cde0',anchor='rm')
        if f in (2,4,6):d.line((27,yi,410,yi),fill=(224,245,255,43))
    for i in range(1,5):
        x=27+round(384*i/5)
        d.line((x,130,x,134),fill='#a3aaba')
    l,m,h,ton,drift,active,num,length=stats
    text=f'{l}/{m}/{h} Hz   {ton}%   {num/(len(y)/SR):.1f}/s   {length} ms'
    d.text((219,150),text,font=font(15),fill='#ecf0fa',anchor='mm')
    return img,start
LEGEND="""Each anonymous tile shows a 2.5-second high-activity excerpt of an outdoor recording. Time goes left to right, ticks every 0.5 s. Frequency runs from 0 to 8 kHz upward on a linear scale. Brighter is stronger, with some background suppression. Short recordings have black padding at right. The numbers below each tile summarize the whole available clip, up to ten seconds. They are dominant frequency 10th/50th/90th percentiles in Hz, tonal concentration %, approximate energy bursts per second, and median burst length in milliseconds. These automatically estimated cues can follow background noise. Focus on the most likely foreground sound. There may be multiple animals or low-quality audio.
Use four categories in this exact order. Birds include songs, individual notes, harsh calls and other bird vocalizations. Amphibians include frogs and toads. Insects include crickets, katydids and cicadas. Mammals include wild and domestic non-human mammals. Judge from the supplied evidence and general knowledge. The categories need not be equally frequent. Express uncertainty through the distribution. Each line must have the requested two-digit ID followed by four space-separated nonnegative integer percentages adding to 100, in order bird amphibian insect mammal. Do not include headings, punctuation or explanations.
"""
GROUP="""Your job is to identify the main type of animal in each of 27 acoustic groups. Each row marked 01 through 27 shows three different representative recordings of one group discovered by audio similarity. They are selected to reflect its range. The groups can contain some unrelated clips, and several groups may represent the same type of animal. Estimate the probability distribution of the foreground animal in a typical recording from each group. Use the three spectrograms, acoustic summaries, and the graph information to make one decision per group. Return exactly 27 lines, in order 01 to 27.
"""
ONE="""Your job is to identify the main type of animal in each of 81 independent field recordings. Each tile has its own ID, 01 through 81 in reading order. Recordings are shuffled. The layout carries no relationship information. Estimate the probability distribution of each tile's foreground animal independently. Return exactly 81 lines, in order 01 to 81.
"""
GRAPH="""Graph information is given in the order of the groups. Each row lists the group ID, cosine similarities between its three representatives (left-middle, left-right, middle-right), percentage of nearest-neighbor links that stay in its group, then the two most connected other groups with the percentages of all links going to each. Larger cosine and more links indicate greater acoustic similarity. Similar groups may still differ in the animal heard.
"""
def main():
    paths=path_map()
    groups={k:read(ROOT/(k+'_groups.json')) for k in ['perch','song']}
    order={k:[p for g in v for p in g['reps']] for k,v in groups.items()}
    tiles={};metrics={}
    for p in sorted(set(sum(order.values(),[]))):
        path=paths[p]
        assert sha256(path.read_bytes()).hexdigest()==path.stem
        y=load(path)
        assert len(y)>=512 and np.any(y)
        stats=describe(y)
        tiles[p],start=tile(y,stats)
        metrics[p]=dict(stats=stats,duration=len(y)/SR,start=start,sha=sha256(tiles[p].tobytes()).hexdigest())
    manifest={}
    for tag,(key,grouped,seed) in NAMES.items():
        members=order[key] if grouped else np.random.default_rng(seed).permutation(order[key]).tolist()
        manifest[tag]=dict(encoding=key,grouped=grouped,clips=members)
        prompt=(GROUP if grouped else ONE)+LEGEND
        if grouped:
            prompt+=GRAPH
            for q in groups[key]:
                a,b=q['linked']
                prompt+=f"{q['group']:02d}  "+' '.join(f'{c:.2f}' for c in q['cos'])+f"  {q['within']}%  G{a[0]:02d} {a[1]}%  G{b[0]:02d} {b[1]}%\n"
        (IN/(tag+'.txt')).write_text(prompt)
        for page in range(3):
            img=Image.new('RGB',(3*(tilew+42),9*(tileh+5)),dark)
            d=ImageDraw.Draw(img)
            for row in range(9):
                for col in range(3):
                    i=page*27+row*3+col
                    x=col*(tilew+42);y=row*(tileh+5)
                    img.paste(tiles[members[i]],(x+40,y))
                    if not grouped or col==0:
                        label=i//3+1 if grouped else i+1
                        d.text((x+20,y+70),f'{label:02d}',font=font(21,True),fill='#7fe0de',anchor='mm')
                    d.line((x,y+tileh+2,x+tilew+41,y+tileh+2),fill='#435166',width=2)
            img.save(IN/f'{tag}_{page+1}.png',compress_level=4)
            saved=Image.open(IN/f'{tag}_{page+1}.png')
            for row in range(9):
                for col in range(3):
                    i=page*27+row*3+col
                    x=col*(tilew+42)+40;y=row*(tileh+5)
                    sample=saved.crop((x,y,x+tilew,y+tileh))
                    assert sha256(sample.tobytes()).hexdigest()==metrics[members[i]]['sha']
        print(tag,key,grouped,len(members),flush=True)
    (ROOT/'assignment.json').write_text(json.dumps(manifest,indent=1)+'\n')
    (ROOT/'measurements.json').write_text(json.dumps(metrics,indent=1)+'\n')
if __name__=='__main__':main()
