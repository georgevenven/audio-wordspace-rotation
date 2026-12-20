"""Collect public listening examples for the local report. Outputs are presentation only."""
from common import *
from glimmer import soft
from metrics import question_options
from pathlib import Path
from collections import defaultdict
import base64,csv,sys,io,wave,math
import numpy as np
import soundfile as sf
from PIL import Image
from matplotlib import colormaps
from scipy.signal import resample_poly

DISPLAY=ROOT/'exhibit'
ASSETS=ROOT/'cache/exhibit'
ASSETS.mkdir(exist_ok=True,parents=True)
def b64(blob,kind):
    return 'data:'+kind+';base64,'+base64.b64encode(blob).decode('ascii')
def pack(y,sr):
    y=np.asarray(y,dtype='f')
    if sr!=16000:y=resample_poly(y,16000,sr)
    peak=max(1.e-6,float(np.max(np.abs(y))))
    # Equal peak level makes playing quiet clips practical. These samples are never used as model inputs.
    samples=np.rint(y*(.82*32767/peak)).astype('<i2')
    target=io.BytesIO()
    with wave.open(target,'wb') as out:
        out.setnchannels(1);out.setsampwidth(2);out.setframerate(16000);out.writeframes(samples.tobytes())
    return b64(target.getvalue(),'audio/wav')
def audio(name,cap=10):
    path=locate(name)
    with sf.SoundFile(path) as f:
        return pack(f.read(round(cap*f.samplerate),dtype='float32',always_2d=True).mean(1),f.samplerate)
def picture(image):
    out=io.BytesIO()
    Image.fromarray(np.ascontiguousarray(image)).save(out,format='WEBP',quality=91,method=4)
    return b64(out.getvalue(),'image/webp')
def panel(array):
    m=np.clip((array[:96].astype('f')+64.)/64.,0.,1.)
    return picture(colormaps['inferno'](m[::-1],bytes=True)[:,:,:3])
def by_key(path):
    with path.open(newline='') as s:
        return {r['id']:r for r in csv.DictReader(s)}
def read_lines(path):
    with path.open() as f:
        for row in f:yield json.loads(row)
def choice(p):
    return [round(float(z),6) for z in soft(p)]
def cases(rows,old,new,limit):
    cells=defaultdict(list)
    for k,v in rows.items():
        cells[(v[old]==v['gold'],v[new]==v['gold'])].append(k)
    order=[(False,True),(True,True),(True,False),(False,False)]
    sample=[]
    for group in cells.values():group.sort(key=lambda k:rank('listening examples',k))
    for i in range(limit):
        for g in order:
            if len(cells[g])>i:sample.append(cells[g][i])
    return sample,{str(int(a))+str(int(b)):len(cells[a,b]) for a,b in order}

def crows():
    check(C/'locked.sha256')
    names={r['id']:r for r in jread(D/'crow-description.json')}
    ledger=by_key(C/'scored.csv')
    vpath=ROOT/'vision/scored.csv'
    vision=by_key(vpath) if vpath.exists() else {}
    evidence=jread(C/'evidence_neural.json')
    kmap=ROOT/'sketch/sketches.json'
    if kmap.exists() and (ROOT/'sketch/scores.sha256').exists():
        sys.path.insert(0,str(ROOT/'sketch'))
        from synth import render,RATE
        from translate import ASK
        catalog=jread(ROOT/'sketch/questions.json')['crow']
        programs=jread(kmap)
    else:programs=None
    sample,counts=cases(ledger,'text','neural',2)
    assert len(sample)==8
    out=[]
    for k in sample:
        r=names[k];v=ledger[k]
        stem=v['audio']
        assert Path(r['paths'][0]).stem==stem
        with np.load(ROOT/'cache/crow-description'/(stem+'.npz')) as d:
            images={'source':panel(d['mel']),'decoder':panel(d['decoder'])}
        images['inverse']=panel(np.load(ROOT/'cache/crow-description-render'/(stem+'.npy')))
        with np.load(ROOT/'cache/vision'/(stem+'.npz')) as d:
            images['similarity']=picture(d['rgb'][::-1])
        votes={f:v[f] for f in ['neural','decoder','mel','duration','text','swapped']}
        if vision:
            assert v['gold']==vision[k]['gold']
            votes.update({f:vision[k][f] for f in ['joint','spec','wrong','matrix']})
        opts=question_options(r)
        options=[opts[m] for m in 'abcd']
        made=[]
        if programs:
            for pos,key in enumerate(catalog[k]['options']):
                prog=programs[key][0]
                labels=[ASK[n][1][prog[n]] for n in ['texture','span','peak','pattern','bend']]
                made.append(dict(sound=pack(render(prog,0),RATE),program=labels))
        f=evidence[k]['feature']
        out.append(dict(id=k,source=stem,audio=audio(r['paths'][0]),images=images,gold=v['gold'],choices=options,
                        votes=votes,generated=made,observation=evidence[k]['text'],span=[f['start_ms'],f['duration']]))
    data=dict(counts=counts,examples=out)
    save(ASSETS/'crow.json',data,True)
    return data

def animal_cases():
    sys.path.insert(0,str(ROOT/'span'))
    from sample import samples,change
    check(ROOT/'span/beans-scores.sha256')
    check(ROOT/'induction/scores.sha256')
    tasks={k:v for k,v in T4.items() if k in ['crow','otter','unseen']}
    with (ROOT/'span/beans-scored.csv').open(newline='') as f:
        allrows=list(csv.DictReader(f))
    planned={}
    for name,t in tasks.items():
        rows={r['id']:dict(gold=r['truth'],old=r['old_s100'],new=r['s100']) for r in allrows
              if r['domain']==name and int(r['duplicate'])==0}
        selected,counts=cases(rows,'old','new',1)
        planned[name]=dict(counts=counts,chosen=selected)
    select={k for s in planned.values() for k in s['chosen']}
    records={r['id']:r for name,t in tasks.items() for r in jread(D/(t+'.json')) if r['id'] in select}
    ledger={v['id']:v for v in allrows if v['id'] in select}
    logits=defaultdict(dict)
    for r in read_lines(ROOT/'induction/predictions.jsonl'):
        g,k,mode,arm=r['key']
        if k in select and mode=='centered' and arm=='s100':logits[k]['original']=r['logits']
    for r in read_lines(ROOT/'span/beans.jsonl'):
        g,k,arm=r['key']
        if k in select and arm in ['quarter','s100','residual']:
            logits[k]['span' if arm=='s100' else arm]=r['logits']
    built={}
    for g,k,h,basis in samples():
        if k not in select:continue
        row=records[k];s=ledger[k]
        values={}
        for mode,col in [('original','old_s100'),('quarter','quarter'),('span','s100'),('residual','residual')]:
            y=change(h,mode,basis)
            similarities=y[:4].astype(float)@y[-1].astype(float)
            prob=choice(logits[k][mode])
            assert int(np.argmax(logits[k][mode]))==int(s[col])
            if mode!='residual':assert int(np.argmax(similarities))==int(s['nearest'])
            values[mode]=dict(prob=prob,cosine=np.round(similarities,6).tolist(),answer=int(s[col]))
        files=row['paths']
        built[k]=dict(id=k,task=g,source=[Path(p).stem for p in files],audio=[audio(p) for p in files],
                      truth=int(s['truth']),values=values,nearest=int(s['nearest']))
    order=[k for name in tasks for k in planned[name]['chosen']]
    assert len(order)==len(built)==len(select)
    result=dict(counts={g:v['counts'] for g,v in planned.items()},examples=[built[k] for k in order])
    save(ASSETS/'animals.json',result,True)
    return result

def command_cases():
    check(ROOT/'span/speech-scores.sha256')
    with (ROOT/'span/speech-scored.csv').open(newline='') as f:
        rows={r['id']:dict(r,gold=r['object'],old=r['old_map'],new=r['map']) for r in csv.DictReader(f) if int(r['duplicate'])==0}
    order,counts=cases(rows,'old','new',2)
    meta=jread(ROOT/'compass/synthetic.json')
    examples=[]
    with np.load(ROOT/'cache/compass/synthetic.npz') as synth,np.load(ROOT/'cache/compass/test.npz') as natural:
        words=['up','right','down','left']
        refs=[pack(synth[next(k for k,v in meta.items() if v['word']==w and v['rate']==175 and v['pitch']==35)],16000) for w in words]
        for k in order:
            r=rows[k];t=int(r['truth'])
            from itertools import permutations
            b=list(list(permutations(range(4)))[int(rank('compass-board',k),16)%24])
            assert b[t]==int(r['object'])
            examples.append(dict(id=k,audio=pack(natural[k],16000),truth=t,board=b,old=int(r['old_map']),
                                 new=int(r['map']),moved=(int(r['remap'])+1)%4,direction=int(r['s100'])))
    result=dict(counts=counts,references=refs,examples=examples)
    save(ASSETS/'speech.json',result,True)
    return result
if __name__=='__main__':
    cases_by_name={'crow':crows,'animals':animal_cases,'speech':command_cases}
    for arg in sys.argv[1:]:
        result=cases_by_name[arg]()
        print(arg,len(result['examples']),result['counts'])

