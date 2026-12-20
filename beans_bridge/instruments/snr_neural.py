"""Apply corresponding level measurements to mel fields and frozen SongMAE outputs."""
from snr import *
from scipy.signal import sosfreqz
import librosa
F=librosa.mel_frequencies(n_mels=130,fmin=20,fmax=16000)[1:-1]
def gain(sos):
    return abs(sosfreqz(sos,worN=F,fs=RATE)[1])**2*np.gradient(F)
def from_field(x):
    m=x.astype(float)[:,3:-3]
    p=10**np.clip((m-m.max())/10,-12,0)
    signal=gain(SIGNAL)@p
    noise=gain(NOISE)@p
    def level(x):
        w=np.lib.stride_tricks.sliding_window_view(x,10)[::5]
        return 10*np.log10(w.mean(axis=1)+1e-14)
    n=level(noise)+19.6
    win=use_range(n)
    quiet=np.percentile(n[win],2)
    # A 5 ms power peak misses the instantaneous crest. Assume 7 dB crest, then deduct 3 dB.
    peak=np.percentile(10*np.log10(signal+1.e-14),99.9)+4
    return int(np.clip(round(peak-quiet),0,95))
def main():
    a=jread(D/(MCQ+'.json'));b=jread(D/(REG+'.json'))
    names=sorted({Path(x['paths'][0]).stem for x in a+b})
    lookup={}
    for k in names:
        with np.load(ROOT/'cache/general'/(k+'.npz')) as d:lookup[k]={j:from_field(d[j]) for j in ['mel','decoder']}
    pred={};jobs={}
    for r in a+b:
        v=lookup[Path(r['paths'][0]).stem];key=r['id']
        if r['task']==REG:pred[key]=v;continue
        opt=question_options(r);assert len(opt)==4
        pred[key]={k:choose(x,opt) for k,x in v.items()}
        q=r['question'].replace('<Audio><AudioHere></Audio>','').strip()
        jobs[key]=task(f"An estimate from the audio encoder puts the weighted peak-to-background level difference around {v['decoder']} dB. "
                  "It is an approximate signal-to-noise ratio from the first ten seconds or less.\n"+q+'\nAnswer with the single best option letter.',symbols='abcd',system='Use the estimated acoustic signal-to-noise ratio in this nature recording to select the most appropriate range.')
    save(I/'snr_latent.json',pred,True)
    freeze_jobs(I/'runs/snr_neural',jobs,['docs/snr.md','instruments/snr.py','instruments/snr_neural.py','instruments/snr_latent.json','bridge/general.py','bridge/song.py','data/'+MCQ+'.json','data/'+REG+'.json'])
    for method in ['decoder','mel']:print(method,np.percentile([x[method] for x in lookup.values()],[1,5,25,50,75,95,99]))
if __name__=='__main__':main()
