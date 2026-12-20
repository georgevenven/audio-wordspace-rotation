"""Acoustic measurements on the same frames, followed by a matched question condition."""
from offsets import *
sys.path.insert(0,str(C))
from choices import freeze_jobs
from questions import job
from evidence import describe,line
freq=librosa.mel_frequencies(n_mels=130,fmin=20,fmax=16000)[1:-1]
bins=np.flatnonzero((freq>125)&(freq<8200))
def load_shifted(f):return np.load(DEST/(f+'.npy')).astype('f')
def acoustic(t):
    files=list(dict.fromkeys(Path(r['paths'][0]).stem for r in jread(D/(t+'.json'))))
    output={}
    for f in files:
        m,b=fields(f)
        values=dict(mel=m,decoder=b,aligned=load_shifted(f))
        if t=='crow-description':values['inverse']=np.load(CACHE/'crow-description-render'/(f+'.npy'))
        peak=bins[np.argmax(m[bins],axis=0)]
        mask=m[bins].max(0)>m[bins].max()-13
        assert mask.sum()>0
        for name,x in values.items():
            summary=output.setdefault(name,dict(clip_accuracy=[],peaks=[],actual=[],own_border=[],errors=[]))
            ix=bins[np.argmax(x[bins],axis=0)]
            own=x[bins].max(0)>x[bins].max()-13
            summary['peaks'].extend(ix[mask])
            summary['actual'].extend(peak[mask])
            summary['own_border'].extend(np.isin(ix[own]%32,[0,31]))
            summary['errors'].extend(np.abs(freq[ix[mask]]-freq[peak[mask]]))
            summary['clip_accuracy'].append(float(np.mean(np.abs(ix[mask]-peak[mask])<=2)))
    metrics={}
    for k,v in output.items():
        ix=np.array(v['peaks'])
        metrics[k]=dict(n=len(files),frames=len(ix),within_two=float(np.mean(np.abs(ix-v['actual'])<=2)),
            mean_clip=float(np.mean(v['clip_accuracy'])),edge=float(np.mean(np.isin(ix%32,[0,31]))),
            own_edge=float(np.mean(v['own_border'])),hz_median=float(np.median(v['errors'])),hz_mean=float(np.mean(v['errors'])))
    print(t,len(files),'within two, median Hz error, own edge',
          {k:[round(m[s],3) for s in ['within_two','hz_median','own_edge']] for k,m in metrics.items()})
    return metrics
def prepare():
    tasks=['crow-description','t1-description-mcq','zebra-description','t1-snr-regression','t1-caption']
    save(I/'offset_recovery.json',{t:acoustic(t) for t in tasks})
    jobs={}
    for r in jread(D/'crow-description.json'):
        f=Path(r['paths'][0]).stem
        obs=describe(load_shifted(f))
        jobs[r['id']]=job(r['question'],line(obs))
    freeze_jobs(I/'runs/crow_aligned',jobs,['instruments/offset_report.py','docs/offsets.md','bridge/offsets.py','bridge/song.py',
        'crow/questions.py','crow/evidence.py','instruments/offset_recovery.json','data/crow-description.json'])
if __name__=='__main__':prepare()
