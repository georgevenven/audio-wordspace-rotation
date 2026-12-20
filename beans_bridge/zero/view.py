"""Controlled, duration-normalized finch images for the same local vision checkpoint."""
from prepare import *
sys.path.insert(0,str(ROOT/'vision'))
from eye import Vision,render_image
from PIL import Image,ImageDraw,ImageFont
from matplotlib import colormaps
from scipy.signal import stft

V=Z/'images'
MODES_IMG=['spec','joint','wrong','matrix','conventional']
SYMBOLS=LAB[FINCH]
CAP=512
SYSTEM=('Decide whether one or several zebra finches are heard. The top panel, when present, is a spectrogram with loud sounds in bright colors. '
        'The lower panel compares times in this same audio. Bright blocks off the diagonal show related timbres. '
        'Both run from the start to the end, left to right. Empty panels supply no information. '
        'Watch for similar pitches and structures recurring within one voice or alternating families of distinct sounds. '
        'One individual can sing a sequence of different syllables. Reply with One or More.')
FONTDIR=Path('/usr/share/fonts/truetype/dejavu')
FONTS=[FONTDIR/'DejaVuSans.ttf',FONTDIR/'DejaVuSans-Bold.ttf']
REG=ImageFont.truetype(str(FONTS[0]),15)
BOLD=ImageFont.truetype(str(FONTS[1]),16)
INK='#213340'
LEFT,RIGHT=70,644
TOP,BOTTOM,HEIGHT=33,284,185

def canvas():
    page=Image.new('RGB',(672,504),'white')
    pen=ImageDraw.Draw(page)
    for top,title,maximum in [(TOP,'Frequency (kHz)',8),(BOTTOM,'Similarity between times',100)]:
        pen.text((LEFT,top-17),title,font=BOLD,fill=INK,anchor='lm')
        pen.rectangle((LEFT-1,top-1,RIGHT,top+HEIGHT),fill='#f2f4f4',outline=INK)
        for j in range(5):
            y=top+HEIGHT-round(HEIGHT*j/4)
            x=LEFT+round((RIGHT-LEFT)*j/4)
            v=str(j*maximum//4)+('%' if maximum==100 else '')
            pen.text((LEFT-9,y),v,font=REG,fill=INK,anchor='rm')
            pen.text((x,top+HEIGHT+7),str(25*j)+'%',font=REG,fill=INK,anchor='mt')
    return page
EMPTY=canvas()
def tile(x):
    return Image.fromarray(x[::-1]).resize((RIGHT-LEFT,HEIGHT),Image.Resampling.BILINEAR)
def cos_rgb(m):
    # Same centered cosine and quantile limits as the original SSM. Cover silent frames too.
    def channel(width):
        z=gaussian_filter1d(m.T,width,axis=0)
        z=norm(z-z.mean(0))
        a=z@z.T
        lo,hi=np.percentile(a,[1,99.5])
        a=np.clip((a-lo)/max(hi-lo,.000001),0,1)
        return np.rint(255*a).astype('u1')
    return np.stack([channel(v) for v in (.5,2,6)],axis=-1)
def panel(y,r,other):
    assert H(y.tobytes())==r['audio']
    f,_,s=stft(y,16000,nperseg=512,noverlap=432)
    db=20*np.log10(np.maximum(np.abs(s),1.e-10))
    spec=tile(colormaps['inferno'](np.clip((db-db.max()+50)/50,0,1),bytes=True)[:,:,:3])
    with np.load(path_for(r,0)) as a,np.load(path_for(other,0)) as b:
        rgb=tile(a['rgb'])
        lower={'matrix':rgb,'joint':rgb,'wrong':tile(b['rgb']),'conventional':tile(cos_rgb(a['mel']))}
    pages={}
    for mode in MODES_IMG:
        p=EMPTY.copy()
        if mode!='matrix':p.paste(spec,(LEFT,TOP))
        if mode in lower:p.paste(lower[mode],(LEFT,BOTTOM))
        pages[mode]=np.asarray(p)
    return pages

def stream(rows):
    from contextlib import ExitStack
    ids=list(rows)
    with ExitStack() as scope:
        bank={i:scope.enter_context(np.load(SUBSET/str(i)/'waveforms.npz')) for i in {r['source'] for r in rows.values()}}
        for i,(key,r) in enumerate(rows.items()):
            alt=rows[ids[(i+1)%len(ids)]]
            yield key,panel(bank[r['source']][key],r,alt)

def prepare():
    check(Z/'features.sha256')
    rows=jread(Z/(FINCH+'.json'))
    V.mkdir(exist_ok=True,parents=True)
    jobs={};start=time.monotonic()
    for i,(k,data) in enumerate(stream(rows)):
        jobs[k]={mode:H(img.tobytes()) for mode,img in data.items()}
        if i%100==0:print('Built',i+1,len(rows),round(time.monotonic()-start,1),'s',flush=True)
    prompts=set(r['prompt'] for r in rows.values());assert len(prompts)==1
    settings=dict(prompt=prompts.pop(),system=SYSTEM,cap=CAP,letters=SYMBOLS,hashes=jobs,
        fonts={p.name:hashfile(p) for p in FONTS},blank=H(EMPTY.tobytes()))
    dst=V/'jobs.json'
    if dst.exists():assert jread(dst)==settings
    else:save(dst,settings,True)
    freeze(V/'inputs.sha256',[dst,Path(__file__),Z/'features.sha256',Z/'echo.py',Z/'prepare.py',ROOT/'docs/zero-echo.md',
        ROOT/'vision/eye.py',ROOT/'bridge/glimmer.py',ROOT/'tools/vision.cpp',ROOT/'tools/read.cpp',
        ROOT/'sources/model.json',ROOT/'sources/chat_template.jinja',ROOT/'sources/llama_sha.txt'])

def read():
    check(V/'inputs.sha256')
    tasks=jread(V/'jobs.json')
    assert tasks['system']==SYSTEM and tasks['cap']==CAP and tasks['letters']==SYMBOLS
    existing={}
    path=V/'answers.jsonl'
    if path.exists():
        inp=H(render_image(tasks['prompt'],SYSTEM))
        for r in map(json.loads,path.read_text().splitlines()):
            key=(r['key'],r['mode']);assert key not in existing and r['symbols']==SYMBOLS
            digest=tasks['blank'] if key==('blank','blank') else tasks['hashes'][key[0]][key[1]]
            assert r['input_sha']==inp and r['image_sha']==digest
            assert r['top']==SYMBOLS[np.argmax(r['logits'])]
            existing[key]=r
    return existing,tasks
def run():
    old,tasks=read()
    rows=jread(Z/(FINCH+'.json'))
    path=V/'answers.jsonl'
    with Vision(max_tokens=CAP) as g,path.open('a',buffering=1) as out:
        def score(k,mode,p):
            if (k,mode) in old:return
            digest=tasks['blank'] if k=='blank' else tasks['hashes'][k][mode]
            assert H(p.tobytes())==digest
            a=g.score_image(p,tasks['prompt'],SYMBOLS,SYSTEM)
            print(json.dumps(dict(key=k,mode=mode,**a),allow_nan=False,separators=(',',':')),file=out)
        score('blank','blank',np.asarray(EMPTY))
        for i,(k,pages) in enumerate(stream(rows),1):
            for mode,img in pages.items():score(k,mode,img)
            if i==1 or i%20==0:print(i,len(rows),g.report(),flush=True)
    answers,_=read()
    assert len(answers)==len(rows)*len(MODES_IMG)+1
    freeze(V/'answers.sha256',[V/'inputs.sha256',path])
def sample():
    data=[r for r in jread(SUBSET/'30/view.json')['rows'] if r['task']==FINCH]
    t=time.monotonic()
    for i,(k,p) in enumerate(stream({r['key']:r for r in data})):
        if i<2:Image.fromarray(p['joint']).save(HOME/('check-'+str(i)+'.png'))
        assert np.array_equal(p['spec'][:BOTTOM],p['joint'][:BOTTOM])
        assert np.array_equal(p['joint'][BOTTOM:],p['matrix'][BOTTOM:])
        assert np.array_equal(p['spec'][BOTTOM:],np.asarray(EMPTY)[BOTTOM:])
        assert np.array_equal(p['wrong'][:BOTTOM],p['joint'][:BOTTOM])
        assert np.array_equal(p['matrix'][:BOTTOM],np.asarray(EMPTY)[:BOTTOM])
        assert len(set(H(v.tobytes()) for v in p.values()))==5
    print(len(data),'images verified',round(time.monotonic()-t,2),'s')
if __name__=='__main__':
    {'prepare':prepare,'run':run,'sample':sample}[sys.argv[1]]()
