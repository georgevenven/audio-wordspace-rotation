"""Dynamic range from latent-only inversion, the ordinary decoder, and fixed frequency shifts."""
from level import HERE,chunks
from snr_neural import *
from offsets import fields,DEST
from metrics import *
from scipy.stats import spearmanr
from beans_next.metrics.regression import extract_numeric_value,mean_absolute_error

def broadband(x):
    p=10**np.clip(x[:,3:-3].astype(float)/10,-12,1)
    total=np.gradient(F)@p
    windows=np.lib.stride_tricks.sliding_window_view(total,10)[::5]
    loud=10*np.log10(windows.mean(1)+1.e-12)
    window=use_range(loud)
    low,quiet,peak=np.percentile(loud[window],[3,10,99.5])
    estimate=10*np.log10(total.max()+1.e-12)+4.-low
    return dict(quiet=float(quiet),loud=float(peak),contrast=float(peak-quiet),
        broadband=int(round(np.clip(estimate,0,95))),weighted=from_field(x))
def measure_all():
    levels={}
    tasks=chunks()
    files=sorted({k for lengths in tasks.values() for k,t in lengths})
    for key in files:
        mel,decoder=fields(key)
        inv=np.concatenate([np.load(HERE/'invert'/f'{key}_{t}.npy') for t in range(0,mel.shape[1],1000)],axis=1)
        offset=np.load(DEST/(key+'.npy'))
        assert inv.shape==mel.shape==decoder.shape==offset.shape
        levels[key]={name:broadband(v) for name,v in [('mel',mel),('decoder',decoder),('inverse',inv),('offset',offset)]}
    save(I/'level_measurements.json',levels,True)
    diagnostic={}
    for part in ['quiet','loud','contrast']:
        data={n:np.array([x[n][part] for x in levels.values()]) for n in ['mel','decoder','inverse','offset']}
        diagnostic[part]={}
        for name,vec in data.items():
            e=vec-data['mel']
            diagnostic[part][name]=dict(n=len(e),mae=float(np.mean(abs(e))),bias=float(np.mean(e)),
                rmse=float(np.sqrt(np.mean(e**2))),spearman=float(spearmanr(vec,data['mel']).statistic))
        print(part,{m:np.round([v['mae'],v['spearman']],3) for m,v in diagnostic[part].items()})
    save(I/'level_recovery.json',diagnostic)
    return levels
def main():
    levels=measure_all()
    predictions={}
    sources=[I/'level_measurements.json',I/'level_score.py',I/'level.py',ROOT/'bridge/offsets.py',ROOT/'bridge/invert.py',ROOT/'docs/level.md',ROOT/'docs/offsets.md']
    for t in (MCQ,REG):
        rows=jread(D/(t+'.json'))
        for r in rows:
            info=levels[Path(r['paths'][0]).stem]
            pred={m+'_'+a:d[a] for m,d in info.items() for a in ['weighted','broadband']}
            if t==MCQ:pred={k:choose(val,question_options(r)) for k,val in pred.items()}
            predictions[r['id']]=pred
    save(I/'level_predictions.json',predictions,True)
    freeze(I/'level_locked.sha256',sources+[I/'level_predictions.json'])
    scores={}
    for t in (MCQ,REG):
        rows=jread(D/(t+'.json'));ans=reference(rows)
        gold=letters(rows,ans) if t==MCQ else [extract_numeric_value(v,unit='db') for v in ans]
        pred={name:[predictions[r['id']][name] for r in rows] for name in next(iter(predictions.values()))}
        score=accuracy_official if t==MCQ else lambda rows,p,y:mean_absolute_error(p,y)
        scores[t]={name:float(score(rows,v,gold)) for name,v in pred.items()}
        print(t,{name:round(v,3) for name,v in scores[t].items()})
    save(I/'level_scores.json',scores)
if __name__=='__main__':main()
