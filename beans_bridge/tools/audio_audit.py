"""Verify every referenced waveform, including files shared with prior scratch work."""
from common import *
from concurrent.futures import ThreadPoolExecutor
import soundfile as sf
import re
SUPPLEMENTS={'t3-vocalization-count-total-mcq','t3-vocalization-presence-binary','t3-species-listing-open-list','zebra-4way','zebra-description'}
def inspect(name):
    p=locate(name)
    assert p.name==Path(name).name and hashfile(p)==p.stem,name
    with sf.SoundFile(p) as f:
        assert f.frames>0 and f.samplerate>0 and f.channels>0 and f.format in ('WAV','WAVEX')
        return p.stem,[f.frames,f.samplerate,f.channels,p.stat().st_size]
def run():
    q=questions()
    assert len(q)==45 and len(q.keys()-SUPPLEMENTS)==40
    for name,rows in q.items():
        assert rows==jread(D/(name+'.json')),name
    paths=sorted({p for g in q.values() for x in g for p in x['paths']})
    data={}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for j,(stem,info) in enumerate(pool.map(inspect,paths),1):
            data[stem]=info
            if j%3000==0:print(j,'/',len(paths),flush=True)
    audit={}
    for name,records in q.items():
        clips=[Path(p).stem for r in records for p in r['paths']]
        audit[name]=dict(n=len(records),headline=name not in SUPPLEMENTS,unique=len(set(clips)),uses=len(clips),
                         sample_rates=dict(Counter(data[s][1] for s in set(clips))),
                         repeated_query_support=sum(x['paths'][-1] in x['paths'][:-1] for x in records),
                         question_review=[r['id'] for r in records if re.search(r'(?i)\b(correct answer|let.s|analysis:|chosen answer|reasoning|the answer is|actual answer|question:|index [0-9]|ground truth|leading option|correct choice)\b',r['question']) or len(r['question'])>1500])
    out=dict(sha256=hashfile(META),tasks=audit,unique_audio=len(data),total_bytes=sum(v[-1] for v in data.values()),
             rows=sum(map(len,q.values())),headline=sum(r['n'] for r in audit.values() if r['headline']))
    save(ROOT/'results/full_audio_manifest.json',data,True)
    save(ROOT/'results/input_audit.json',out)
    freeze(ROOT/'results/input_audit.sha256',[ROOT/'results/full_audio_manifest.json',ROOT/'results/input_audit.json',Path(__file__),ROOT/'common.py',*[D/(t+'.json') for t in q]])
    print('all verified',out['rows'],'questions',out['unique_audio'],'audio files',round(out['total_bytes']/1e9,2),'GB')
if __name__=='__main__': run()
