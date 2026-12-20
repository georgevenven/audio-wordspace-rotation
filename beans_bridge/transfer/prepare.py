from common import *
from choices import task,freeze_jobs
import sys
sys.path.insert(0,str(C));sys.path.insert(0,str(OFFICIAL))
from beans_next.post_process.answers import question_options
from evidence import *
from scipy.signal import find_peaks
from collections import Counter
TASKS={'description':'t1-description-mcq','zebra':'zebra-description','behavior':'t2-behavior'}
ARMS=['text','neural','direct','mismatch']
SYS="""You are comparing descriptions of an animal recording. Choose the best answer using the question and any acoustic observations. These measurements can be approximate, especially the note count and harmonic spacing. A spectral peak is not necessarily the fundamental. Similar-sounding events may repeat, and a recording can include background animals. For behavior recall the species' vocal repertoire when the question names it. Answer with just the letter."""
def recurrence(z,events):
    if not events:return '',0
    # Assign a new local symbol to a timbre dissimilar to earlier ones. Reset on every clip.
    u=z-np.median(z,axis=0,keepdims=True)
    av=np.stack([u[a:b].mean(0) for a,b in events])
    av=av/np.maximum(1.e-6,np.linalg.norm(av,axis=1,keepdims=True))
    chosen=[];letters=[]
    for j,v in enumerate(av):
        if not chosen or max(av[chosen]@v)<.63:chosen.append(j)
        letters.append(chr(ord('A')+int(np.argmax(av[chosen]@v))%26))
    return ' '.join(letters),len(chosen)
def summary(m,z):
    m=m.astype(float)
    q=m[GOOD];p=power(q-q.max())
    raw=smooth(db(p.sum(0)),1.2)
    noise,high=np.percentile(raw,[15,99.5])
    cut=noise+max(.42*(high-noise),high-noise-25)
    spans0=[(a,b) for a,b in spans(raw>cut,5) if b-a>=3]
    if not spans0:spans0=[(0,len(raw))]
    bright=[k for k in spans0 if raw[k[0]:k[1]].max()>high-17]
    if not bright:bright=spans0
    keep=sorted(sorted(bright,key=lambda k:-raw[k[0]:k[1]].max())[:13])
    refs,unique=recurrence(z,keep)
    overall=raw>=cut
    if not overall.any():overall[:]=True
    peaks=F[q[:,overall].argmax(0)]
    activity=int(np.round(100*np.mean(overall)))
    dominant=np.percentile(peaks,[10,50,90])
    lens=[(b-a)*5 for a,b in bright]
    grouped=[]
    for a,b in keep:
        pitch=F[q[:,a:b].argmax(0)]
        grouped.append(f'{a/200:.2f}s/{ir((b-a)*5)}ms/{ir(np.median(pitch),50)}Hz')
    content=(f"Excerpt {len(raw)/200:.2f} s. Foreground active {activity}%. About {len(bright)} prominent events, typical duration {ir(np.median(lens))} ms. "
             f"Strongest-frequency 10th, 50th and 90th percentiles: {' '.join(str(ir(k,50)) for k in dominant)} Hz.\n"
             f"Prominent events in order, shown as start/length/peak: {', '.join(grouped)}.\n"
             f"Similar timbres repeat a symbol: {refs}.\n")
    d=describe(m)
    return content+line(d)
def get(r,mode):
    key=Path(r['paths'][0]).stem
    with np.load(ROOT/'cache/general'/(key+'.npz')) as data:
        if mode=='neural':
            m=data['decoder'].astype('f');z=np.repeat(data['z'].astype('f'),5,axis=0)[:m.shape[1]]
        else:
            m=data['mel'].astype('f');z=m[GOOD].T
        return summary(m,z)
def prepare(name):
    t=TASKS[name];v=jread(D/(t+'.json'))
    fields={}
    for k in ('neural','direct'):
        fields[k]={r['id']:get(r,k) for r in v}
    dst=ROOT/'transfer'/name
    dest=dst/'observations.json'
    if dest.exists():assert jread(dest)==fields
    else:save(dest,fields,True)
    for k in ARMS:
        jobs={}
        for j,r in enumerate(v):
            opts=question_options(r)
            assert tuple(opts)==tuple('abcd'[:len(opts)]) and 2<=len(opts)<=4
            question=r['question'].replace('<Audio><AudioHere></Audio>','').strip()
            if name=='zebra':question='Plains zebra recording. '+question
            if k!='text':
                a=fields['neural'][v[(j+1)%len(v)]['id']] if k=='mismatch' else fields[k][r['id']]
                question='Acoustic observations\n'+a+'\n\n'+question
            choices='abcd'[:len(opts)] if name!='zebra' else 'ABCD'
            jobs[r['id']]=task(question+'\nChoose a single letter.',choices,SYS)
        freeze_jobs(dst/k,jobs,['docs/transfer.md','crow/evidence.py','bridge/general.py','bridge/song.py','transfer/prepare.py','data/'+t+'.json',str(dest.relative_to(ROOT))])
if __name__=='__main__':
    for k in sys.argv[1:] or TASKS:prepare(k)
